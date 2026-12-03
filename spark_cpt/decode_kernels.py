"""Fused Triton kernels for one-token Spark decode in the rollout sampler.

A decode step per layer is then: norm, QKV and gate GEMMs, rotary + cache write, split-K attention and
its gated reduce, O GEMM, residual add + norm, gate/up GEMM, GELU * up, down GEMM. Each kernel keeps
the rounding points of the unfused BF16 path (FP32 math, BF16 at the same places), so outputs differ
from it only by FP32 summation order.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

SPLIT = 512


@triton.jit
def _add_rms_kernel(HIDDEN, DELTA, WEIGHT, OUT, EPS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                    ADD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    inside = col < WIDTH
    hidden = tl.load(HIDDEN + row * WIDTH + col, inside, other=0)
    if ADD:
        delta = tl.load(DELTA + row * WIDTH + col, inside, other=0)
        hidden = (hidden.to(tl.float32) + delta.to(tl.float32)).to(HIDDEN.dtype.element_ty)
        tl.store(HIDDEN + row * WIDTH + col, hidden, inside)
    x = hidden.to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, 0) / WIDTH + EPS)
    normalized = x * inverse
    normalized *= tl.load(WEIGHT + col, inside, other=0).to(tl.float32)
    tl.store(OUT + row * WIDTH + col, normalized.to(OUT.dtype.element_ty), inside)


def add_rms_norm(hidden, delta, weight, eps, out):
    """``hidden += delta`` (rounded to hidden's dtype) when ``delta`` is given; ``out = RMSNorm(hidden) * weight``."""
    rows, width = hidden.shape
    _add_rms_kernel[(rows,)](hidden, hidden if delta is None else delta, weight, out, EPS=eps, WIDTH=width,
                             BLOCK=triton.next_power_of_2(width), ADD=delta is not None, num_warps=8)
    return out


@triton.jit
def _rope_cache_kernel(QKV, QUERY, KEYS, VALUES, COS, SIN, AT, qkv_stride, row_stride, head_stride, pos_stride,
                       HEADS: tl.constexpr, KV: tl.constexpr, DIM: tl.constexpr, HALF: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    d = tl.arange(0, DIM)
    source = QKV + row * qkv_stride + head * DIM
    x = tl.load(source + d)
    at = tl.load(AT).to(tl.int64)
    if head < HEADS + KV:
        work = x.to(tl.float32)
        first = d < HALF
        rotated = d < 2 * HALF
        partner = tl.load(source + tl.where(first, d + HALF, d - HALF), mask=rotated, other=0).to(tl.float32)
        index = tl.where(first, d, d - HALF)
        cos = tl.load(COS + index, mask=rotated, other=1.0)
        sin = tl.load(SIN + index, mask=rotated, other=0.0)
        y = tl.where(first, work * cos - partner * sin, work * cos + partner * sin)
        y = tl.where(rotated, y, work).to(QUERY.dtype.element_ty)
        if head < HEADS:
            tl.store(QUERY + (row * HEADS + head) * DIM + d, y)
        else:
            tl.store(KEYS + row * row_stride + (head - HEADS) * head_stride + at * pos_stride + d, y)
    else:
        tl.store(VALUES + row * row_stride + (head - HEADS - KV) * head_stride + at * pos_stride + d, x)


def rope_cache(qkv, query, keys, values, cos, sin, at):
    """Rotary on the query and key heads of ``qkv`` (leading ``2 * len(cos)`` channels, FP32), query into
    ``query`` [rows, heads, dim]; key and value written to cache index ``at`` of ``keys``/``values``."""
    rows, heads, dim = query.shape
    kv = keys.shape[1]
    _rope_cache_kernel[(rows, heads + 2 * kv)](qkv, query, keys, values, cos, sin, at, qkv.stride(0),
                                               keys.stride(0), keys.stride(1), keys.stride(2), HEADS=heads,
                                               KV=kv, DIM=dim, HALF=cos.shape[0], num_warps=4)


@triton.jit
def _attn_split_kernel(QUERY, KEYS, VALUES, POSITIONS, PADS, T, MAXES, SUMS, ACCS, row_stride, head_stride,
                       pos_stride, n_keys, window, splits, KV: tl.constexpr, GROUP: tl.constexpr,
                       DIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_SIZE: tl.constexpr,
                       GLOBAL: tl.constexpr, SCALE: tl.constexpr):
    program = tl.program_id(0)
    split = tl.program_id(1)
    row = (program // KV).to(tl.int64)
    group = program % KV
    t = tl.load(T)
    pad = tl.load(PADS + row)
    m = tl.arange(0, BLOCK_M)
    d = tl.arange(0, DIM)
    best = tl.full([BLOCK_M], float("-inf"), tl.float32)
    total = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, DIM], tl.float32)
    start = split * SPLIT_SIZE
    stop = tl.minimum(start + SPLIT_SIZE, n_keys)
    if GLOBAL:
        stop = tl.minimum(stop, t + 1)
    # Entire left-padding splits contain no usable keys. Skipping them also
    # makes bucket-padding rows cheap when their pad is beyond the cache.
    if start < stop and t >= pad and (not GLOBAL or stop > pad):
        query = tl.load(QUERY + (row * KV * GROUP + group * GROUP + m[:, None]) * DIM + d[None, :],
                        mask=(m < GROUP)[:, None], other=0)
        key_base = KEYS + row * row_stride + group * head_stride
        value_base = VALUES + row * row_stride + group * head_stride
        for first in range(start, stop, BLOCK_N):
            offs = first + tl.arange(0, BLOCK_N)
            inside = offs < stop
            if GLOBAL:
                valid = inside & (offs >= pad)
            else:
                position = tl.load(POSITIONS + offs, mask=inside, other=-1)
                valid = inside & (position >= pad) & (position > t - window) & (position >= 0)
            key = tl.load(key_base + offs[:, None] * pos_stride + d[None, :], mask=valid[:, None], other=0)
            scores = tl.dot(query, tl.trans(key)) * SCALE
            scores = tl.where(valid[None, :], scores, float("-inf"))
            new_best = tl.maximum(best, tl.max(scores, 1))
            rescale = tl.where(best == float("-inf"), 0.0, tl.exp(best - new_best))
            weights = tl.where(valid[None, :], tl.exp(scores - new_best[:, None]), 0.0)
            value = tl.load(value_base + offs[:, None] * pos_stride + d[None, :], mask=valid[:, None], other=0)
            acc = acc * rescale[:, None] + tl.dot(weights.to(value.dtype), value)
            total = total * rescale + tl.sum(weights, 1)
            best = new_best
    slot = (program * splits + split).to(tl.int64) * GROUP
    keep = m < GROUP
    tl.store(MAXES + slot + m, best, mask=keep)
    tl.store(SUMS + slot + m, total, mask=keep)
    tl.store(ACCS + (slot + m[:, None]) * DIM + d[None, :], acc, mask=keep[:, None])


@triton.jit
def _attn_reduce_kernel(MAXES, SUMS, ACCS, GATE, OUT, splits, gate_stride, HEADS: tl.constexpr,
                        GROUP: tl.constexpr, DIM: tl.constexpr, SPLITS_P2: tl.constexpr, CHUNK: tl.constexpr):
    head = tl.program_id(0).to(tl.int64)  # row * heads + query head
    program, member = head // GROUP, head % GROUP
    s = tl.arange(0, SPLITS_P2)
    present = s < splits
    base = program * splits * GROUP + member
    split_best = tl.load(MAXES + base + s * GROUP, mask=present, other=float("-inf"))
    best = tl.max(split_best, 0)
    weight = tl.where(split_best == float("-inf"), 0.0, tl.exp(split_best - best))
    denominator = tl.sum(weight * tl.load(SUMS + base + s * GROUP, mask=present, other=0.0), 0)
    d = tl.arange(0, DIM)
    c = tl.arange(0, CHUNK)
    numerator = tl.zeros([DIM], tl.float32)
    for first in range(0, splits, CHUNK):
        rows = first + c
        inside = rows < splits
        chunk_best = tl.load(MAXES + base + rows * GROUP, mask=inside, other=float("-inf"))
        chunk_weight = tl.where(chunk_best == float("-inf"), 0.0, tl.exp(chunk_best - best))
        partial = tl.load(ACCS + (base + rows[:, None] * GROUP) * DIM + d[None, :], mask=inside[:, None], other=0.0)
        numerator += tl.sum(chunk_weight[:, None] * partial, 0)
    attended = tl.where(denominator > 0, numerator / denominator, 0.).to(OUT.dtype.element_ty).to(tl.float32)
    score = tl.load(GATE + (head // HEADS) * gate_stride + head % HEADS).to(tl.float32)
    gate = tl.sigmoid(score).to(OUT.dtype.element_ty).to(tl.float32)
    tl.store(OUT + head * DIM + d, (attended * gate).to(OUT.dtype.element_ty))


def split_size(rows, kv, n_keys):
    """Keys per split: enough splits that ~1k programs run at once, at most 512 keys each."""
    return max(32, min(512, triton.next_power_of_2(max(1, rows * kv * n_keys // 1024))))


def decode_attention(query, keys, values, positions, pads, t, gate, out, scratch, *, n_keys, window, is_global):
    """Grouped-query attention of one query token per row over cache keys ``[0, n_keys)``, masked like the
    rollout sampler (left padding, global causal limit ``t``, local ring ``positions``), times
    ``sigmoid(gate)`` per head. ``out`` is [rows, heads * dim]; ``scratch`` holds the split partials."""
    rows, heads, dim = query.shape
    kv = keys.shape[1]
    group = heads // kv
    size = split_size(rows, kv, n_keys)
    splits = triton.cdiv(n_keys, size)
    maxes, sums, accs = scratch
    assert maxes.numel() >= rows * heads * splits
    _attn_split_kernel[(rows * kv, splits)](query, keys, values, positions, pads, t, maxes, sums, accs,
                                            keys.stride(0), keys.stride(1), keys.stride(2), n_keys, window, splits,
                                            KV=kv, GROUP=group, DIM=dim, BLOCK_M=16, BLOCK_N=16,
                                            SPLIT_SIZE=size, GLOBAL=is_global, SCALE=dim ** -0.5, num_warps=1)
    _attn_reduce_kernel[(rows * heads,)](maxes, sums, accs, gate, out, splits, gate.stride(0), HEADS=heads,
                                         GROUP=group, DIM=dim, SPLITS_P2=triton.next_power_of_2(splits), CHUNK=16,
                                         num_warps=4)
    return out


@triton.jit
def _sample_kernel(LOGITS, TOKENS, RUNNING, LIVE, PRODUCED, FINISHED, CAP, OUT_TOKENS, OUT_LOGP, STEP, SEED, EOS, INVALID,
                   SUPPORT, temperature, out_stride, VOCAB: tl.constexpr, SIZE: tl.constexpr,
                   RESTRICT: tl.constexpr, BLOCK: tl.constexpr, GREEDY: tl.constexpr,
                   PAD: tl.constexpr, N_EOS: tl.constexpr):
    row = tl.program_id(0)
    step = tl.load(STEP)
    cols = tl.arange(0, BLOCK)
    base = LOGITS + row.to(tl.int64) * VOCAB
    # Original-row identity survives compaction. Hash the step independently;
    # positional seed addition aliases (step,row) pairs for large batches.
    original_row = tl.load(LIVE + row)
    seed = tl.load(SEED) + step * 0x9e3779b1 + original_row
    top = tl.full([BLOCK], float("-inf"), tl.float32)
    top_index = tl.zeros([BLOCK], tl.int32)
    top_value = tl.zeros([BLOCK], tl.float32)
    lane_max = tl.full([BLOCK], float("-inf"), tl.float32)
    lane_sum = tl.zeros([BLOCK], tl.float32)
    for first in range(0, SIZE, BLOCK):
        index = first + cols
        inside = index < SIZE
        token_id = (tl.load(SUPPORT + index, inside, other=0) if RESTRICT else index).to(tl.int32)
        x = tl.load(base + token_id, mask=inside, other=float("-inf"))
        if GREEDY:
            score = x
        else:
            x = x / temperature
            score = x - tl.log(-tl.log(tl.rand(seed, index)))
        better = score > top
        top = tl.where(better, score, top)
        top_index = tl.where(better, token_id, top_index)
        top_value = tl.where(better, x, top_value)
        new_max = tl.maximum(lane_max, x)
        rescale = tl.where(new_max == float("-inf"), 0.0, tl.exp(lane_max - new_max))
        lane_sum = lane_sum * rescale + tl.where(inside, tl.exp(x - new_max), 0.0)
        lane_max = new_max
    best = tl.max(top, 0)
    winner = tl.min(tl.where(top == best, top_index, VOCAB), 0)
    chosen = tl.max(tl.where((top_index == winner) & (top == best), top_value, float("-inf")), 0)
    peak = tl.max(lane_max, 0)
    logp = chosen - peak - tl.log(tl.sum(lane_sum * tl.exp(lane_max - peak), 0))
    running = tl.load(RUNNING + row) != 0
    bad = running & ((logp != logp) | (tl.abs(logp) == float('inf')) |
                     (peak != peak) | (tl.abs(peak) == float('inf')))
    if bad:
        tl.store(INVALID + original_row, 1)
        tl.store(RUNNING + row, 0)
    running = running & ~bad
    token = tl.where(running, winner, PAD).to(tl.int64)
    if running:
        live = tl.load(LIVE + row)
        tl.store(OUT_TOKENS + live * out_stride + step, token)
        tl.store(OUT_LOGP + live * out_stride + step, logp)
        ended = token < 0
        for i in tl.static_range(N_EOS):
            ended = ended | (token == tl.load(EOS + i))
        produced = tl.load(PRODUCED + live) + 1
        tl.store(PRODUCED + live, produced)
        tl.store(FINISHED + live, ((tl.load(FINISHED + live) != 0) | ended).to(tl.int8))
        tl.store(RUNNING + row, ((ended == 0) & (produced < tl.load(CAP + live))).to(tl.int8))
    tl.store(TOKENS + row, token)


def sample(logits, tokens, running, live, produced, finished, cap, out_tokens, out_logp, step, seed, eos, *,
           temperature, pad, support=None, invalid=None):
    """For each of ``logits``' rows: sample from ``softmax(logits / temperature)`` (Gumbel-max with Philox
    keyed on ``seed``, ``step`` and the row; argmax when ``temperature <= 0``) and, for running rows, record
    the token and its behaviour log probability at column ``step`` of original row ``live[row]``, then
    update ``produced``, ``finished`` and ``running`` (end token or cap). ``tokens[row]`` gets the token
    (``pad`` for stopped rows). Boolean state tensors are int8."""
    rows, vocab = logits.shape
    greedy = temperature <= 0
    size = vocab if support is None else support.numel()
    invalid = torch.zeros_like(produced, dtype=torch.int8) if invalid is None else invalid
    _sample_kernel[(rows,)](logits, tokens, running, live, produced, finished, cap, out_tokens, out_logp, step, seed,
                            eos, invalid, logits if support is None else support,
                            1.0 if greedy else float(temperature), out_tokens.stride(0), VOCAB=vocab,
                            SIZE=size, RESTRICT=support is not None,
                            BLOCK=min(2048, triton.next_power_of_2(size)), GREEDY=greedy, PAD=pad,
                            N_EOS=eos.numel(), num_warps=8)


def scratch(rows, heads, capacity, dim, device):
    """Split partials for up to ``rows`` rows over at most ``capacity`` keys."""
    splits = triton.cdiv(capacity, 32)
    return (torch.empty(rows * heads * splits, device=device),
            torch.empty(rows * heads * splits, device=device),
            torch.empty(rows * heads * splits * dim, device=device))


@triton.jit
def _bookkeep(TOKENS, LOGP, RUNNING, LIVE, PRODUCED, FINISHED, CAP, OUT_TOKENS, OUT_LOGP, EOS,
              n, step, stride, PAD: tl.constexpr, N_EOS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inside = row < n
    running = tl.load(RUNNING + row, inside, other=0) != 0
    live = tl.load(LIVE + row, inside, other=0).to(tl.int64)
    token = tl.where(running, tl.load(TOKENS + row, inside, other=PAD), PAD)
    ended = tl.full((BLOCK,), False, tl.int1)
    for i in tl.static_range(N_EOS):
        ended = ended | (token == tl.load(EOS + i))
    ended = ended & running
    produced = tl.load(PRODUCED + live, inside, other=0) + running.to(tl.int64)
    tl.store(OUT_TOKENS + live * stride + step, token, inside & running)
    tl.store(OUT_LOGP + live * stride + step, tl.load(LOGP + row, inside, other=0), inside & running)
    tl.store(PRODUCED + live, produced, inside)
    tl.store(FINISHED + live, (tl.load(FINISHED + live, inside, other=0) != 0) | ended, inside)
    tl.store(RUNNING + row, running & ~ended & (produced < tl.load(CAP + live, inside, other=0)), inside)
    tl.store(TOKENS + row, token, inside)


def bookkeep(tokens, logp, running, live, produced, finished, cap, out_tokens, out_logp, eos, *, step, pad):
    """Fuse host-loop bookkeeping without changing PyTorch sampling or RNG draws."""
    _bookkeep[(triton.cdiv(tokens.numel(), 128),)](tokens, logp, running, live, produced,
        finished, cap, out_tokens, out_logp, eos, tokens.numel(), step, out_tokens.stride(0),
        PAD=pad, N_EOS=eos.numel(), BLOCK=128, num_warps=4)
