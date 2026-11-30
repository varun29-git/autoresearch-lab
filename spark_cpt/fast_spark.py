"""Fused Spark attention and feed-forward for the ROCm FP8 training path.

``install()`` swaps the forwards of ``terminus.spark.SparkAttention`` and ``SparkFeedForward``:

- one Triton kernel applies Spark RoPE (partial on global layers) to the fused QKV projection and
  writes Q, K and V token-major for varlen attention; its backward applies the inverse rotation
  straight into dQKV;
- AITER CK varlen attention runs over every token, with row padding as its own segments, so no
  gather/scatter is needed (padding has no targets and never shares a segment with real tokens);
- one kernel each for the sigmoid output gate and GELU(gate) * up, forward and backward;
- activations stay BF16 (the FP8 linear quantizes BF16 input), with no FP32 round trips.

With ``FUSED["fp8"]`` on the ROCm FP8 linears are folded into three autograd functions (QKV + RoPE,
gate + output projection, gate_up + GELU*up + down) whose elementwise kernels also emit the 128x128
block-scaled FNUZ codes the next GEMM consumes: the GELU and gate forwards write the down/o inputs and
the GELU backward writes the gate_up output gradient. Each kernel rounds to BF16 where the unfused path
stores BF16 and then runs the ``_scale``/``_fnuz`` code of ``quantize_both``, so codes, scales and every
GEMM operand are bit-identical; only the BF16 round trip through HBM is gone. (A RoPE-backward variant
was slower than RoPE + ``quantize_both`` on gfx942 and is not used.) ``overlap_o_wgrad`` runs the o_proj
wgrad on a side stream under the attention backward; ``atomic_bwd`` selects AITER's atomic attention
backward.

The first ``BF16_FORWARD_LAYERS`` layers run their forward GEMMs in BF16 and keep the FP8 backward:
Spark's early layers turn FP8 forward error into large gradient error (fp8_layer_policy: on BOS-prefixed
real text, all-FP8 gradients reach cosine 0.85 / 1.6x group norm against FP32 on some batches, BF16 forward
in layers 0-3 holds 0.90+ like pure BF16, while an FP8 backward alone matches BF16). Layer indices come
from ``install()`` (blocks built afterwards) or ``mark_layers(model)``.

``rowwise`` swaps the 128-block recipe for one FP8 scale per token row (activations, gradients) and per
channel (weights), so hipBLASLt applies scales in the GEMM epilogue (forward/dgrad ~23% faster than the
block GEMMs on gfx942), with BF16 wgrads (no column codes; faster than FP8 1Dx1D for qkv/o/down). This is a
recipe change, not a fusion: on BOS-prefixed real text it matched the block recipe's gradient fidelity
against FP32 (fp8_layer_policy). The norm producer's block codes are unused on this path.

Math matches the reference: rotation, gate and GELU in FP32 with the reference's BF16 rounding points.
Calls the fused path cannot serve (KV cache, padded masks, unfused projections, CPU) fall back to the
reference forwards.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from production.amd.fp8_kernels import FP8, FP8_MAX, _fnuz, _scale

_REFERENCE = {}
_SEGMENTS = {}
FUSED = {"rope": True, "gate": True, "gelu": True, "fp8": True, "atomic_bwd": False, "overlap_o_wgrad": False,
         "rowwise": False}
BF16_FORWARD_LAYERS = 4
ACTIVATION_EPS = 1e-5  # quantize_directions default, used by DenseFP8 for forward activations


@triton.jit
def _emit_both(x, rb, cb, M, K, PAD, CR, SR, CC, SC, EPS: tl.constexpr, LIMIT: tl.constexpr):
    """Body of ``fp8_kernels._both`` after its load, for a BF16 128x128 tile: row and column codes/scales.

    BF16 -> FP32 is exact, so holding the tile in BF16 changes no value. Column codes are stored through
    ``tl.trans`` (as ``fp8_kernels_v2._both_v2_hold``): same addresses and values, coalesced writes.
    """
    rows = rb * 128 + tl.arange(0, 128)
    cols = cb * 128 + tl.arange(0, 128)
    x = tl.where((rows < M)[:, None], x, 0.0)
    amplitude = tl.abs(x.to(tl.float32))
    row_scale = _scale(tl.max(amplitude, 1), EPS, LIMIT)
    col_scale = _scale(tl.max(amplitude, 0), EPS, LIMIT)
    row_codes = _fnuz(x.to(tl.float32), row_scale[:, None], LIMIT).to(CR.dtype.element_ty)
    tl.store(CR + rows[:, None] * K + cols[None, :], row_codes, (rows[:, None] < M) & (cols[None, :] < K))
    tl.store(SR + rows + cb * M, row_scale, rows < M)
    col_q = tl.trans(_fnuz(x.to(tl.float32), col_scale[None, :], LIMIT).to(CC.dtype.element_ty))
    tl.store(CC + cols[:, None] * PAD + rows[None, :], col_q, (cols[:, None] < K) & (rows[None, :] < PAD))
    tl.store(SC + rb * K + cols, col_scale, cols < K)


def _both_buffers(m, k, device):
    """Same layouts as ``fp8_kernels.quantize_both``."""
    padded = triton.cdiv(m, 128) * 128
    row_codes = torch.empty((m, k), device=device, dtype=FP8)
    row_scales = torch.empty((k // 128, m), device=device, dtype=torch.float32).T
    col_codes = torch.empty((k, padded), device=device, dtype=FP8)
    col_scales = torch.empty((padded // 128, k), device=device, dtype=torch.float32)
    return padded, (row_codes, row_scales, col_codes, col_scales)


def _pairs(buffers):
    row_codes, row_scales, col_codes, col_scales = buffers
    return (row_codes, row_scales), (col_codes, col_scales.T)


@triton.jit
def _rope_kernel(X, x_stride, x_offset, COS, SIN, cs_stride, cs_rows, Y, y_stride, y_offset, M,
                 HEAD_DIM: tl.constexpr, HALF: tl.constexpr, ROT: tl.constexpr, SIGN: tl.constexpr,
                 BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    head = tl.program_id(1)
    cols = tl.arange(0, HEAD_DIM)
    mask = (rows < M)[:, None]
    x_base = X + rows[:, None].to(tl.int64) * x_stride + x_offset + head * HEAD_DIM
    x = tl.load(x_base + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    if ROT > 0:
        in_rot = (cols < ROT)[None, :]
        first = cols < HALF
        partner = tl.where(first, cols + HALF, cols - HALF)
        xp = tl.load(x_base + partner[None, :], mask=mask & in_rot, other=0.0).to(tl.float32)
        index = (rows % cs_rows).to(tl.int64)[:, None] * cs_stride + (cols % HALF)[None, :]
        c = tl.load(COS + index, mask=mask & in_rot, other=1.0)
        s = tl.load(SIN + index, mask=mask & in_rot, other=0.0)
        sign = tl.where(first, -SIGN, SIGN).to(tl.float32)
        x = tl.where(in_rot, x * c + sign[None, :] * (xp * s), x)
    y_base = Y + rows[:, None].to(tl.int64) * y_stride + y_offset + head * HEAD_DIM
    tl.store(y_base + cols[None, :], x.to(Y.dtype.element_ty), mask=mask)


def _rope(source, source_offset, cos, sin, target, target_offset, heads, head_dim, rot, sign):
    rows = source.shape[0]
    half = max(rot // 2, 1)
    _rope_kernel[(triton.cdiv(rows, 16), heads)](
        source, source.stride(0), source_offset, cos, sin, cos.stride(0), cos.shape[0],
        target, target.stride(0), target_offset, rows,
        HEAD_DIM=head_dim, HALF=half, ROT=rot, SIGN=sign, BLOCK_M=16, num_warps=4)


def _rope_forward(qkv, cos, sin, heads, kv_heads, head_dim, rot):
    rows = qkv.shape[0]
    q = qkv.new_empty(rows, heads, head_dim)
    k = qkv.new_empty(rows, kv_heads, head_dim)
    v = qkv.new_empty(rows, kv_heads, head_dim)
    q2, k2, v2 = (x.view(rows, -1) for x in (q, k, v))
    _rope(qkv, 0, cos, sin, q2, 0, heads, head_dim, rot, 1)
    _rope(qkv, heads * head_dim, cos, sin, k2, 0, kv_heads, head_dim, rot, 1)
    _rope(qkv, (heads + kv_heads) * head_dim, cos, sin, v2, 0, kv_heads, head_dim, 0, 1)
    return q, k, v


class _QKVRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, cos, sin, heads, kv_heads, head_dim, rot):
        q, k, v = _rope_forward(qkv, cos, sin, heads, kv_heads, head_dim, rot)
        ctx.save_for_backward(cos, sin)
        ctx.config = (qkv.shape[1], heads, kv_heads, head_dim, rot)
        return q, k, v

    @staticmethod
    def backward(ctx, dq, dk, dv):
        cos, sin = ctx.saved_tensors
        return _rope_backward(dq, dk, dv, cos, sin, *ctx.config), None, None, None, None, None, None


def _rope_backward(dq, dk, dv, cos, sin, width, heads, kv_heads, head_dim, rot):
    rows = dq.shape[0]
    dqkv = dq.new_empty(rows, width)
    dq, dk, dv = (x.contiguous().view(rows, -1) for x in (dq, dk, dv))
    _rope(dq, 0, cos, sin, dqkv, 0, heads, head_dim, rot, -1)
    _rope(dk, 0, cos, sin, dqkv, heads * head_dim, kv_heads, head_dim, rot, -1)
    _rope(dv, 0, cos, sin, dqkv, (heads + kv_heads) * head_dim, kv_heads, head_dim, 0, -1)
    return dqkv


@triton.jit
def _gate_forward_kernel(O, G, Y, M, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    head = tl.program_id(1)
    cols = tl.arange(0, HEAD_DIM)
    row_mask = rows < M
    offsets = rows[:, None].to(tl.int64) * (HEADS * HEAD_DIM) + head * HEAD_DIM + cols[None, :]
    o = tl.load(O + offsets, mask=row_mask[:, None], other=0.0).to(tl.float32)
    score = tl.load(G + rows.to(tl.int64) * HEADS + head, mask=row_mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(score).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + offsets, (o * gate[:, None]).to(Y.dtype.element_ty), mask=row_mask[:, None])


@triton.jit
def _gate_backward_kernel(DY, O, G, DO, DG, M, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                          BLOCK_M: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    head = tl.program_id(1)
    cols = tl.arange(0, HEAD_DIM)
    row_mask = rows < M
    offsets = rows[:, None].to(tl.int64) * (HEADS * HEAD_DIM) + head * HEAD_DIM + cols[None, :]
    dy = tl.load(DY + offsets, mask=row_mask[:, None], other=0.0).to(tl.float32)
    o = tl.load(O + offsets, mask=row_mask[:, None], other=0.0).to(tl.float32)
    score = tl.load(G + rows.to(tl.int64) * HEADS + head, mask=row_mask, other=0.0).to(tl.float32)
    sig = tl.sigmoid(score)
    gate = sig.to(tl.bfloat16).to(tl.float32)
    tl.store(DO + offsets, (dy * gate[:, None]).to(DO.dtype.element_ty), mask=row_mask[:, None])
    dgate = tl.sum(dy * o, axis=1)
    tl.store(DG + rows.to(tl.int64) * HEADS + head, (dgate * sig * (1.0 - sig)).to(DG.dtype.element_ty),
             mask=row_mask)


def _gate_forward(output, score):
    rows, heads, head_dim = output.shape
    result = output.new_empty(rows, heads * head_dim)
    _gate_forward_kernel[(triton.cdiv(rows, 16), heads)](output, score, result, rows, HEADS=heads,
                                                           HEAD_DIM=head_dim, BLOCK_M=16, num_warps=4)
    return result


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, score):
        output, score = output.contiguous(), score.contiguous()
        ctx.save_for_backward(output, score)
        return _gate_forward(output, score)

    @staticmethod
    def backward(ctx, grad):
        output, score = ctx.saved_tensors
        rows, heads, head_dim = output.shape
        grad = grad.contiguous()
        d_output, d_score = torch.empty_like(output), torch.empty_like(score)
        _gate_backward_kernel[(triton.cdiv(rows, 16), heads)](grad, output, score, d_output, d_score, rows,
                                                                HEADS=heads, HEAD_DIM=head_dim, BLOCK_M=16,
                                                                num_warps=4)
        return d_output, d_score


@triton.jit
def _gelu_mul_forward_kernel(GU, A, M, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows < M)[:, None] & (cols < N)[None, :]
    base = rows[:, None].to(tl.int64) * (2 * N) + cols[None, :]
    g = tl.load(GU + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + N, mask=mask, other=0.0).to(tl.float32)
    gelu = (0.5 * g * (1.0 + tl.math.erf(g * 0.7071067811865476))).to(tl.bfloat16).to(tl.float32)
    tl.store(A + rows[:, None].to(tl.int64) * N + cols[None, :], (gelu * u).to(A.dtype.element_ty), mask=mask)


@triton.jit
def _gelu_mul_backward_kernel(GU, DA, DGU, M, N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows < M)[:, None] & (cols < N)[None, :]
    base = rows[:, None].to(tl.int64) * (2 * N) + cols[None, :]
    g = tl.load(GU + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + N, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(DA + rows[:, None].to(tl.int64) * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865476))
    gelu = (g * cdf).to(tl.bfloat16).to(tl.float32)
    d_gelu = (d * u).to(tl.bfloat16).to(tl.float32)
    pdf = tl.exp(-0.5 * g * g) * 0.3989422804014327
    tl.store(DGU + base, (d_gelu * (cdf + g * pdf)).to(DGU.dtype.element_ty), mask=mask)
    tl.store(DGU + base + N, (d * gelu).to(DGU.dtype.element_ty), mask=mask)


def _gelu_mul_forward(gate_up):
    rows, width = gate_up.shape
    result = gate_up.new_empty(rows, width // 2)
    grid = (triton.cdiv(rows, 32), triton.cdiv(width // 2, 128))
    _gelu_mul_forward_kernel[grid](gate_up, result, rows, N=width // 2, BLOCK_M=32, BLOCK_N=128, num_warps=4)
    return result


class _GeluMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up):
        gate_up = gate_up.contiguous()
        ctx.save_for_backward(gate_up)
        return _gelu_mul_forward(gate_up)

    @staticmethod
    def backward(ctx, grad):
        (gate_up,) = ctx.saved_tensors
        rows, width = gate_up.shape
        d_gate_up = torch.empty_like(gate_up)
        grid = (triton.cdiv(rows, 32), triton.cdiv(width // 2, 128))
        _gelu_mul_backward_kernel[grid](gate_up, grad.contiguous(), d_gate_up, rows, N=width // 2,
                                        BLOCK_M=32, BLOCK_N=128, num_warps=4)
        return d_gate_up


@triton.jit
def _gelu_mul_fp8_kernel(GU, CR, SR, CC, SC, M, N: tl.constexpr, PAD, EPS: tl.constexpr, LIMIT: tl.constexpr):
    rb = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)
    rows = rb * 128 + tl.arange(0, 128)
    cols = cb * 128 + tl.arange(0, 128)
    mask = (rows < M)[:, None]
    base = rows[:, None] * (2 * N) + cols[None, :]
    g = tl.load(GU + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + N, mask=mask, other=0.0).to(tl.float32)
    gelu = (0.5 * g * (1.0 + tl.math.erf(g * 0.7071067811865476))).to(tl.bfloat16).to(tl.float32)
    _emit_both((gelu * u).to(tl.bfloat16), rb, cb, M, N, PAD, CR, SR, CC, SC, EPS, LIMIT)


@triton.jit
def _gelu_mul_backward_fp8_kernel(GU, DA, CR, SR, CC, SC, M, N: tl.constexpr, PAD, LIMIT: tl.constexpr):
    rb = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)
    rows = rb * 128 + tl.arange(0, 128)
    cols = cb * 128 + tl.arange(0, 128)
    mask = (rows < M)[:, None]
    base = rows[:, None] * (2 * N) + cols[None, :]
    g = tl.load(GU + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + N, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(DA + rows[:, None] * N + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865476))
    gelu = (g * cdf).to(tl.bfloat16).to(tl.float32)
    d_gelu = (d * u).to(tl.bfloat16).to(tl.float32)
    pdf = tl.exp(-0.5 * g * g) * 0.3989422804014327
    d_gate = (d_gelu * (cdf + g * pdf)).to(tl.bfloat16)
    d_up = (d * gelu).to(tl.bfloat16)
    _emit_both(d_gate, rb, cb, M, 2 * N, PAD, CR, SR, CC, SC, 0.0, LIMIT)
    _emit_both(d_up, rb, cb + N // 128, M, 2 * N, PAD, CR, SR, CC, SC, 0.0, LIMIT)


@triton.jit
def _gate_fp8_kernel(O, G, CR, SR, CC, SC, M, PAD, HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
                     EPS: tl.constexpr, LIMIT: tl.constexpr):
    rb = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)
    rows = rb * 128 + tl.arange(0, 128)
    cols = cb * 128 + tl.arange(0, 128)
    row_mask = rows < M
    o = tl.load(O + rows[:, None] * (HEADS * HEAD_DIM) + cols[None, :], mask=row_mask[:, None],
                other=0.0).to(tl.float32)
    score = tl.load(G + rows * HEADS + (cb * 128) // HEAD_DIM, mask=row_mask, other=0.0).to(tl.float32)
    gate = tl.sigmoid(score).to(tl.bfloat16).to(tl.float32)
    _emit_both((o * gate[:, None]).to(tl.bfloat16), rb, cb, M, HEADS * HEAD_DIM, PAD, CR, SR, CC, SC, EPS, LIMIT)


def gelu_mul_fp8(gate_up):
    """FP8 row and column operands of GELU(gate) * up, as ``quantize_both(gelu_mul(gate_up))``."""
    rows, width = gate_up.shape
    padded, buffers = _both_buffers(rows, width // 2, gate_up.device)
    _gelu_mul_fp8_kernel[(padded // 128, width // 256)](gate_up, *buffers, rows, width // 2, padded,
                                                        ACTIVATION_EPS, FP8_MAX, num_warps=8)
    return _pairs(buffers)


def gelu_mul_backward_fp8(gate_up, grad):
    """``quantize_both(gelu_mul backward, eps=0)`` of d(gate_up)."""
    rows, width = gate_up.shape
    padded, buffers = _both_buffers(rows, width, gate_up.device)
    _gelu_mul_backward_fp8_kernel[(padded // 128, width // 256)](gate_up, grad, *buffers, rows, width // 2,
                                                                 padded, FP8_MAX, num_warps=8)
    return _pairs(buffers)


def output_gate_fp8(output, score):
    """``quantize_both(output_gate(output, score))``."""
    rows, heads, head_dim = output.shape
    padded, buffers = _both_buffers(rows, heads * head_dim, output.device)
    _gate_fp8_kernel[(padded // 128, heads * head_dim // 128)](output, score, *buffers, rows, padded, HEADS=heads,
                                                               HEAD_DIM=head_dim, EPS=ACTIVATION_EPS,
                                                               LIMIT=FP8_MAX, num_warps=8)
    return _pairs(buffers)


@triton.jit
def _rows_kernel(X, C, S, M, K, x_stride, EPS: tl.constexpr, LIMIT: tl.constexpr, BLOCK_M: tl.constexpr,
                 BLOCK_K: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    live = rows < M
    source = X + rows[:, None].to(tl.int64) * x_stride
    amax = tl.zeros((BLOCK_M,), tl.float32)
    for start in range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K)
        x = tl.load(source + cols[None, :], mask=live[:, None] & (cols < K)[None, :], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(x), 1))
    scale = _scale(amax, EPS, LIMIT)
    inverse = 1.0 / scale
    tl.store(S + rows, scale, live)
    target = C + rows[:, None].to(tl.int64) * K
    for start in range(0, K, BLOCK_K):
        cols = start + tl.arange(0, BLOCK_K)
        mask = live[:, None] & (cols < K)[None, :]
        y = tl.load(source + cols[None, :], mask=mask, other=0.0).to(tl.float32) * inverse[:, None]
        y = tl.where(tl.abs(y) < float("inf"), tl.minimum(tl.maximum(y, -LIMIT), LIMIT), float("nan"))
        tl.store(target + cols[None, :], y.to(C.dtype.element_ty), mask)


def quantize_rows(values, eps):
    """One FNUZ scale per row (``_scale`` of the whole-row amax): codes (M, K) and FP32 scales (M, 1)."""
    values = values if values.stride(-1) == 1 else values.contiguous()
    rows, width = values.shape
    codes = torch.empty(rows, width, device=values.device, dtype=FP8)
    scales = torch.empty(rows, 1, device=values.device, dtype=torch.float32)
    _rows_kernel[(triton.cdiv(rows, 8),)](values, codes, scales, rows, width, values.stride(0), EPS=eps,
                                          LIMIT=FP8_MAX, BLOCK_M=8, BLOCK_K=512, num_warps=4)
    return codes, scales


def _row_mm(lhs, rhs):
    """lhs @ rhs.T for rowwise operands; hipBLASLt applies both scale vectors in the epilogue."""
    return torch._scaled_mm(lhs[0], rhs[0].T, scale_a=lhs[1], scale_b=rhs[1].T, out_dtype=torch.bfloat16)


def _row_weight(module):
    """Rowwise codes of W (forward, one scale per output channel) and of W.T (dgrad, one per input channel).

    Keyed on the weight's version like BitLinear's FP8 cache and also dropped by clear_fp8_weight_cache."""
    weight = module.weight
    identity = (weight.data_ptr(), weight._version)
    cached = getattr(module, "_row_weight_cache", None)
    if cached is None or cached[0] != identity:
        values = weight.detach().float()
        cached = (identity, quantize_rows(values, 0.0), quantize_rows(values.T.contiguous(), 0.0))
        module._row_weight_cache = cached
    return cached[1], cached[2]


@triton.jit
def _gelu_mul_backward_act_kernel(GU, DA, DGU, A, M, N: tl.constexpr, BLOCK_M: tl.constexpr,
                                  BLOCK_N: tl.constexpr):
    """``_gelu_mul_backward_kernel`` that also re-emits the forward GELU(gate) * up for the down wgrad."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows < M)[:, None] & (cols < N)[None, :]
    base = rows[:, None].to(tl.int64) * (2 * N) + cols[None, :]
    narrow = rows[:, None].to(tl.int64) * N + cols[None, :]
    g = tl.load(GU + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(GU + base + N, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(DA + narrow, mask=mask, other=0.0).to(tl.float32)
    cdf = 0.5 * (1.0 + tl.math.erf(g * 0.7071067811865476))
    gelu = (g * cdf).to(tl.bfloat16).to(tl.float32)
    d_gelu = (d * u).to(tl.bfloat16).to(tl.float32)
    pdf = tl.exp(-0.5 * g * g) * 0.3989422804014327
    tl.store(DGU + base, (d_gelu * (cdf + g * pdf)).to(DGU.dtype.element_ty), mask=mask)
    tl.store(DGU + base + N, (d * gelu).to(DGU.dtype.element_ty), mask=mask)
    forward = (0.5 * g * (1.0 + tl.math.erf(g * 0.7071067811865476))).to(tl.bfloat16).to(tl.float32)
    tl.store(A + narrow, (forward * u).to(A.dtype.element_ty), mask=mask)


def gelu_mul_backward_act(gate_up, grad):
    """(d gate_up, GELU(gate) * up) in BF16, bit-identical to the unfused backward and forward."""
    rows, width = gate_up.shape
    d_gate_up = torch.empty_like(gate_up)
    act = gate_up.new_empty(rows, width // 2)
    grid = (triton.cdiv(rows, 32), triton.cdiv(width // 2, 128))
    _gelu_mul_backward_act_kernel[grid](gate_up, grad.contiguous(), d_gate_up, act, rows, N=width // 2,
                                        BLOCK_M=32, BLOCK_N=128, num_warps=4)
    return d_gate_up, act


def _operands(module, values):
    """Weight codes as BitLinear caches them; call with grad enabled so the transposed pair exists."""
    from production.amd.backend import quantize_weight

    return module._weight_operands(values) or quantize_weight(module.weight, transposed=True,
                                                              weight_mode=module.weight_mode)


def _gemm(lhs, rhs, module, role):
    from production.amd.backend import gemm

    if role == "wgrad":
        return gemm(lhs, rhs, backend=module.linear_backend, rhs_group_size=1, out_dtype=torch.float32,
                    splits=module.fp8_wgrad_splits or 1, role="wgrad", weight_shape=module.weight.shape)
    return gemm(lhs, rhs, backend=module.linear_backend, role=role, weight_shape=module.weight.shape)


def _columns(flat):
    from production.amd.backend import quantize_directions

    return quantize_directions(flat, rowwise=False, transposed=True)[1]


def _gradient(grad, need_w):
    from production.amd.backend import quantize_directions

    return quantize_directions(grad.reshape(-1, grad.shape[-1]), rowwise=True, transposed=need_w, eps=0.0)


_SIDE_STREAMS = {}


def _side_stream(device):
    if device not in _SIDE_STREAMS:
        _SIDE_STREAMS[device] = torch.cuda.Stream(device=device)
    return _SIDE_STREAMS[device]


class _QKVRopeLinear(torch.autograd.Function):
    """qkv_proj (rows from the norm producer) + RoPE.

    With an o_proj ``handoff`` the o_proj wgrad launched on a side stream by ``_GateLinear`` (so it runs
    under the attention backward) is returned here as the gradient of ``o_weight``: autograd and DDP still
    see exactly one gradient for that parameter, after the main stream has waited for the side stream.
    """

    @staticmethod
    def forward(ctx, normed, weight, o_weight, module, operands, rows, cos, sin, heads, kv_heads, head_dim, rot,
                handoff, bf16):
        need_w = ctx.needs_input_grad[1]
        flat = normed.reshape(-1, normed.shape[-1])
        xt = _columns(flat) if need_w else (None, None)
        qkv = flat @ weight.to(flat.dtype).T if bf16 else _gemm(rows, operands[0], module, "forward")
        query, key, value = _rope_forward(qkv, cos, sin, heads, kv_heads, head_dim, rot)
        ctx.save_for_backward(cos, sin, *xt, *operands[1])
        ctx.module, ctx.shape, ctx.config, ctx.handoff = module, normed.shape, (heads, kv_heads, head_dim, rot), handoff
        ctx.width = qkv.shape[1]
        return query, key, value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dq, dk, dv):
        cos, sin, xc, xs, wc, ws = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[:2]
        g, gt = _gradient(_rope_backward(dq, dk, dv, cos, sin, ctx.width, *ctx.config), need_w)
        dw = _gemm(gt, (xc, xs), ctx.module, "wgrad") if need_w else None
        dx = _gemm(g, (wc, ws), ctx.module, "dgrad").view(ctx.shape) if need_x else None
        d_o = None
        if ctx.handoff is not None and "dw" in ctx.handoff:
            main = torch.cuda.current_stream()
            main.wait_event(ctx.handoff.pop("event"))
            d_o = ctx.handoff.pop("dw")
            d_o.record_stream(main)
        return dx, dw, d_o, None, None, None, None, None, None, None, None, None, None, None


class _GateLinear(torch.autograd.Function):
    """Sigmoid head gate + o_proj; the gate kernel writes the o_proj FP8 input directly."""

    @staticmethod
    def forward(ctx, output, score, weight, module, operands, handoff, bf16):
        output, score = output.contiguous(), score.contiguous()
        need_w = ctx.needs_input_grad[2]
        if bf16:
            gated = _gate_forward(output, score)
            xt = _columns(gated) if need_w else (None, None)
            result = gated @ weight.to(gated.dtype).T
        else:
            x, xt = output_gate_fp8(output, score)
            result = _gemm(x, operands[0], module, "forward")
        ctx.save_for_backward(output, score, *(xt if need_w else (None, None)), *operands[1])
        ctx.module, ctx.handoff = module, handoff
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        output, score, xc, xs, wc, ws = ctx.saved_tensors
        need_w = ctx.needs_input_grad[2]
        rows, heads, head_dim = output.shape
        g, gt = _gradient(grad, need_w)
        defer = need_w and ctx.handoff is not None
        dw = _gemm(gt, (xc, xs), ctx.module, "wgrad") if need_w and not defer else None
        d_gated = _gemm(g, (wc, ws), ctx.module, "dgrad")
        d_output, d_score = torch.empty_like(output), torch.empty_like(score)
        _gate_backward_kernel[(triton.cdiv(rows, 16), heads)](d_gated, output, score, d_output, d_score, rows,
                                                                HEADS=heads, HEAD_DIM=head_dim, BLOCK_M=16,
                                                                num_warps=4)
        if defer:
            side = _side_stream(grad.device)
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                ctx.handoff["dw"] = _gemm(gt, (xc, xs), ctx.module, "wgrad")
                event = torch.cuda.Event()
                event.record(side)
            for tensor in (*gt, xc, xs):
                tensor.record_stream(side)
            ctx.handoff["event"] = event
        return d_output, d_score, dw, None, None, None, None


class _FeedForward(torch.autograd.Function):
    """gate_up_proj + GELU(gate)*up + down_proj with FP8 operands written by the GELU kernels."""

    @staticmethod
    def forward(ctx, normed, gate_up_weight, down_weight, gate_up_module, down_module, gate_up_ops, down_ops,
                rows, bf16):
        need_gu, need_down = ctx.needs_input_grad[1:3]
        flat = normed.reshape(-1, normed.shape[-1])
        xt = _columns(flat) if need_gu else (None, None)
        if bf16:
            gate_up = flat @ gate_up_weight.to(flat.dtype).T
            act = _gelu_mul_forward(gate_up)
            act_t = _columns(act) if need_down else (None, None)
            result = act @ down_weight.to(act.dtype).T
        else:
            gate_up = _gemm(rows, gate_up_ops[0], gate_up_module, "forward")
            act, act_t = gelu_mul_fp8(gate_up)
            result = _gemm(act, down_ops[0], down_module, "forward")
        ctx.save_for_backward(gate_up, *xt, *(act_t if need_down else (None, None)), *gate_up_ops[1], *down_ops[1])
        ctx.modules, ctx.shape = (gate_up_module, down_module), normed.shape
        return result.view(*normed.shape[:-1], -1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        gate_up, xc, xs, ac, as_, guc, gus, dc, ds = ctx.saved_tensors
        need_x, need_gu, need_down = ctx.needs_input_grad[:3]
        gate_up_module, down_module = ctx.modules
        g, gt = _gradient(grad, need_down)
        d_down = _gemm(gt, (ac, as_), down_module, "wgrad") if need_down else None
        d_act = _gemm(g, (dc, ds), down_module, "dgrad")
        h, ht = gelu_mul_backward_fp8(gate_up, d_act)
        d_gate_up = _gemm(ht, (xc, xs), gate_up_module, "wgrad") if need_gu else None
        dx = _gemm(h, (guc, gus), gate_up_module, "dgrad").view(ctx.shape) if need_x else None
        return dx, d_gate_up, d_down, None, None, None, None, None, None


def _wgrad(grad, values):
    return torch.mm(grad.T, values, out_dtype=torch.float32)


def _hand_off(handoff):
    """Main-stream gradient of the o_proj weight computed on the side stream by ``_GateRow``."""
    if handoff is None or "dw" not in handoff:
        return None
    main = torch.cuda.current_stream()
    main.wait_event(handoff.pop("event"))
    dw = handoff.pop("dw")
    dw.record_stream(main)
    return dw


class _QKVRopeRow(torch.autograd.Function):
    """Rowwise-FP8 qkv_proj + RoPE; BF16 wgrad from the saved BF16 input (o_proj handoff as above)."""

    @staticmethod
    def forward(ctx, normed, weight, o_weight, module, cos, sin, heads, kv_heads, head_dim, rot, handoff, bf16):
        flat = normed.reshape(-1, normed.shape[-1])
        if bf16:
            qkv = flat @ weight.to(flat.dtype).T
        else:
            qkv = _row_mm(quantize_rows(flat, ACTIVATION_EPS), _row_weight(module)[0])
        query, key, value = _rope_forward(qkv, cos, sin, heads, kv_heads, head_dim, rot)
        ctx.save_for_backward(cos, sin, flat if ctx.needs_input_grad[1] else None)
        ctx.module, ctx.shape, ctx.config, ctx.handoff = module, normed.shape, (heads, kv_heads, head_dim, rot), handoff
        ctx.width = qkv.shape[1]
        return query, key, value

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dq, dk, dv):
        cos, sin, flat = ctx.saved_tensors
        need_x, need_w = ctx.needs_input_grad[:2]
        g = _rope_backward(dq, dk, dv, cos, sin, ctx.width, *ctx.config)
        dw = _wgrad(g, flat) if need_w else None
        dx = _row_mm(quantize_rows(g, 0.0), _row_weight(ctx.module)[1]).view(ctx.shape) if need_x else None
        return dx, dw, _hand_off(ctx.handoff), None, None, None, None, None, None, None, None, None


class _GateRow(torch.autograd.Function):
    """Sigmoid head gate + rowwise-FP8 o_proj; the wgrad recomputes the gated input instead of saving it."""

    @staticmethod
    def forward(ctx, output, score, weight, module, handoff, bf16):
        output, score = output.contiguous(), score.contiguous()
        gated = _gate_forward(output, score)
        if bf16:
            result = gated @ weight.to(gated.dtype).T
        else:
            result = _row_mm(quantize_rows(gated, ACTIVATION_EPS), _row_weight(module)[0])
        ctx.save_for_backward(output, score)
        ctx.module, ctx.handoff = module, handoff
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        output, score = ctx.saved_tensors
        need_w = ctx.needs_input_grad[2]
        rows, heads, head_dim = output.shape
        grad = grad.reshape(rows, -1).contiguous()
        d_gated = _row_mm(quantize_rows(grad, 0.0), _row_weight(ctx.module)[1])
        d_output, d_score = torch.empty_like(output), torch.empty_like(score)
        _gate_backward_kernel[(triton.cdiv(rows, 16), heads)](d_gated, output, score, d_output, d_score, rows,
                                                                HEADS=heads, HEAD_DIM=head_dim, BLOCK_M=16,
                                                                num_warps=4)
        dw = None
        if need_w and ctx.handoff is not None:
            side = _side_stream(grad.device)
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                ctx.handoff["dw"] = _wgrad(grad, _gate_forward(output, score))
                event = torch.cuda.Event()
                event.record(side)
            for tensor in (grad, output, score):
                tensor.record_stream(side)
            ctx.handoff["event"] = event
        elif need_w:
            dw = _wgrad(grad, _gate_forward(output, score))
        return d_output, d_score, dw, None, None, None


class _FeedForwardRow(torch.autograd.Function):
    """Rowwise-FP8 gate_up + GELU(gate)*up + down; BF16 wgrads, the down input re-emitted by the GELU backward."""

    @staticmethod
    def forward(ctx, normed, gate_up_weight, down_weight, gate_up_module, down_module, bf16):
        flat = normed.reshape(-1, normed.shape[-1])
        if bf16:
            gate_up = flat @ gate_up_weight.to(flat.dtype).T
            act = _gelu_mul_forward(gate_up)
            result = act @ down_weight.to(act.dtype).T
        else:
            gate_up = _row_mm(quantize_rows(flat, ACTIVATION_EPS), _row_weight(gate_up_module)[0])
            act = _gelu_mul_forward(gate_up)
            result = _row_mm(quantize_rows(act, ACTIVATION_EPS), _row_weight(down_module)[0])
        ctx.save_for_backward(flat, gate_up)
        ctx.modules, ctx.shape = (gate_up_module, down_module), normed.shape
        return result.view(*normed.shape[:-1], -1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        flat, gate_up = ctx.saved_tensors
        need_x, need_gu, need_down = ctx.needs_input_grad[:3]
        gate_up_module, down_module = ctx.modules
        g = grad.reshape(-1, grad.shape[-1]).contiguous()
        d_act = _row_mm(quantize_rows(g, 0.0), _row_weight(down_module)[1])
        d_gate_up, act = gelu_mul_backward_act(gate_up, d_act)
        d_down = _wgrad(g, act) if need_down else None
        del act
        d_gu = _wgrad(d_gate_up, flat) if need_gu else None
        dx = _row_mm(quantize_rows(d_gate_up, 0.0), _row_weight(gate_up_module)[1]).view(ctx.shape) if need_x else None
        return dx, d_gu, d_down, None, None, None


def _fp8_ready(*modules):
    from production.amd import backend

    return backend._DEFER_STATE is None and all(
        getattr(module, "linear_backend", "").startswith("rocm_fp8") for module in modules)


def _bf16_forward(module):
    return getattr(module, "_layer_index", BF16_FORWARD_LAYERS) < BF16_FORWARD_LAYERS


def mark_layers(model):
    """Record each block's index on its attention and feed-forward (for models built before ``install()``)."""
    for index, layer in enumerate(model.layers):
        layer.attn._layer_index = layer.ffn._layer_index = index


def qkv_rope(qkv, cos, sin, heads, kv_heads, head_dim, rot):
    return _QKVRope.apply(qkv, cos, sin, heads, kv_heads, head_dim, rot)


def output_gate(output, score):
    return _Gate.apply(output, score)


def gelu_mul(gate_up):
    return _GeluMul.apply(gate_up)


def segments(document_layout, batch, length, device):
    """Cumulative boundaries over every token: each document, plus each row's padding tail."""
    if document_layout is None:
        return torch.arange(0, (batch + 1) * length, length, device=device, dtype=torch.int32), length
    # Keyed by the layout object itself, held alive by the cache: an (id, data_ptr) key also matches the next
    # micro-batch's layout when it reuses a freed layout's addresses, which returned stale boundaries.
    cached = _SEGMENTS.get("last")
    if cached is None or cached[0] is not document_layout or cached[1] != (batch, length, device):
        bounds, ends = [0], {}
        for row, _, end in document_layout.spans:
            ends.setdefault(row, []).append(end)
        for row in range(batch):
            row_ends = ends.get(row, [])
            bounds += [row * length + end for end in row_ends]
            if not row_ends or row_ends[-1] < length:
                bounds.append((row + 1) * length)
        longest = max(b - a for a, b in zip(bounds, bounds[1:]))
        cached = _SEGMENTS["last"] = (document_layout, (batch, length, device),
                                      (torch.tensor(bounds, dtype=torch.int32).to(device), longest))
    return cached[2]


def _table(values):
    return values.reshape(-1, values.shape[-1]).float().contiguous()


def attention_forward(self, hidden, cos, sin, attention_mask=None, cache=None, *, value_source=None,
                      hidden_fp8=None, document_layout=None):
    if (cache is not None or attention_mask is not None or not self.config.fuse_projections
            or not hidden.is_cuda or getattr(self, "stability_probe", None) is not None):
        return _REFERENCE["attention"](self, hidden, cos, sin, attention_mask, cache, value_source=value_source,
                                       hidden_fp8=hidden_fp8, document_layout=document_layout)
    from aiter.ops.mha import flash_attn_varlen_func

    from production.amd.backend import _rows

    config = self.config
    batch, length, dim = hidden.shape
    rows = batch * length
    hidden = hidden.to(torch.bfloat16)
    rowwise = FUSED["rowwise"]
    fp8 = (FUSED["fp8"] and FUSED["rope"] and FUSED["gate"] and (rowwise or hidden_fp8 is not None)
           and isinstance(self.attn_sub_norm, nn.Identity) and _fp8_ready(self.qkv_proj, self.o_proj))
    if not fp8:
        qkv = self.qkv_proj(hidden, activation_rows=hidden_fp8).view(rows, -1)
    score = F.linear(hidden, self.g_proj.weight.to(hidden.dtype)).view(rows, config.n_heads)
    layer_cos = cos.full if self.is_global_layer else cos.local
    layer_sin = sin.full if self.is_global_layer else sin.local
    handoff = {} if fp8 and FUSED["overlap_o_wgrad"] and self.o_proj.weight.requires_grad else None
    bf16 = _bf16_forward(self)
    if fp8 and rowwise:
        query, key, value = _QKVRopeRow.apply(
            hidden, self.qkv_proj.weight, self.o_proj.weight if handoff is not None else None, self.qkv_proj,
            _table(layer_cos), _table(layer_sin), config.n_heads, config.n_kv_heads, config.head_dim,
            2 * layer_cos.shape[-1], handoff, bf16)
    elif fp8:
        query, key, value = _QKVRopeLinear.apply(
            hidden, self.qkv_proj.weight, self.o_proj.weight if handoff is not None else None, self.qkv_proj,
            _operands(self.qkv_proj, hidden), None if bf16 else _rows(hidden, hidden_fp8), _table(layer_cos),
            _table(layer_sin), config.n_heads, config.n_kv_heads, config.head_dim, 2 * layer_cos.shape[-1],
            handoff, bf16)
    elif FUSED["rope"]:
        query, key, value = qkv_rope(qkv, _table(layer_cos), _table(layer_sin), config.n_heads,
                                     config.n_kv_heads, config.head_dim, 2 * layer_cos.shape[-1])
    else:
        from terminus.spark import _apply_spark_rotary

        q_width, kv_width = config.n_heads * config.head_dim, config.n_kv_heads * config.head_dim
        query, key, value = qkv.split((q_width, kv_width, kv_width), dim=-1)
        cos_rows, sin_rows = (_table(x).repeat(rows // _table(x).shape[0], 1)[:, None] for x in (layer_cos, layer_sin))
        query = _apply_spark_rotary(query.view(rows, config.n_heads, config.head_dim), cos_rows, sin_rows)
        key = _apply_spark_rotary(key.view(rows, config.n_kv_heads, config.head_dim), cos_rows, sin_rows)
        value = value.reshape(rows, config.n_kv_heads, config.head_dim).contiguous()
    bounds, longest = segments(document_layout, batch, length, hidden.device)
    window = (-1, -1) if self.is_global_layer else (config.local_attention_window - 1, 0)
    # production.amd.attention uses the deterministic backward because the atomic one returned NaNs on short
    # causal local sequences in a reduced (non-hd256) model; ``atomic_bwd`` opts in after the hd256 varlen
    # stress test in attn_bwd_probe. RTNE matches the PyTorch BF16 rounding convention.
    output = flash_attn_varlen_func(query, key, value, bounds, bounds, longest, longest, causal=True,
                                    window_size=window, deterministic=not FUSED["atomic_bwd"], how_v3_bf16_cvt=0,
                                    return_lse=torch.is_grad_enabled())
    output = output[0] if isinstance(output, tuple) else output
    if fp8 and rowwise:
        return _GateRow.apply(output, score, self.o_proj.weight, self.o_proj, handoff, bf16).view(batch, length, dim)
    if fp8:
        return _GateLinear.apply(output, score, self.o_proj.weight, self.o_proj, _operands(self.o_proj, output),
                                 handoff, bf16).view(batch, length, dim)
    if FUSED["gate"]:
        gated = output_gate(output, score).view(batch, length, dim)
    else:
        gated = (output * torch.sigmoid(score.float()).to(output.dtype)[..., None]).view(batch, length, dim)
    return self.o_proj(self.attn_sub_norm(gated))


def feed_forward(self, hidden, hidden_fp8=None):
    if not self.fuse_projections or not hidden.is_cuda:
        return _REFERENCE["ffn"](self, hidden, hidden_fp8)
    if (FUSED["fp8"] and FUSED["gelu"] and (FUSED["rowwise"] or hidden_fp8 is not None)
            and isinstance(self.ffn_sub_norm, nn.Identity) and _fp8_ready(self.gate_up_proj, self.down_proj)):
        from production.amd.backend import _rows

        hidden = hidden.to(torch.bfloat16)
        bf16 = _bf16_forward(self)
        if FUSED["rowwise"]:
            return _FeedForwardRow.apply(hidden, self.gate_up_proj.weight, self.down_proj.weight, self.gate_up_proj,
                                         self.down_proj, bf16)
        return _FeedForward.apply(hidden, self.gate_up_proj.weight, self.down_proj.weight, self.gate_up_proj,
                                  self.down_proj, _operands(self.gate_up_proj, hidden),
                                  _operands(self.down_proj, hidden), None if bf16 else _rows(hidden, hidden_fp8),
                                  bf16)
    gate_up = self.gate_up_proj(hidden.to(torch.bfloat16), activation_rows=hidden_fp8)
    if FUSED["gelu"]:
        activations = gelu_mul(gate_up.view(-1, gate_up.shape[-1])).view(*gate_up.shape[:-1], -1)
    else:
        gate, up = gate_up.chunk(2, dim=-1)
        activations = F.gelu(gate) * up
    return self.down_proj(self.ffn_sub_norm(activations))


def _block_init(self, config, *, layer_index):
    _REFERENCE["block_init"](self, config, layer_index=layer_index)
    self.attn._layer_index = self.ffn._layer_index = layer_index


def _clear_weight_cache(self):
    _REFERENCE["clear_cache"](self)
    self._row_weight_cache = None


def install():
    """Swap in the fused forwards; ``SPARK_FUSED="atomic_bwd=1,overlap_o_wgrad=1"`` overrides ``FUSED`` and
    ``SPARK_BF16_FWD_LAYERS`` overrides ``BF16_FORWARD_LAYERS``."""
    global BF16_FORWARD_LAYERS
    import os

    from terminus.model import BitLinear
    from terminus.spark import SparkAttention, SparkBlock, SparkFeedForward

    for item in filter(None, os.environ.get("SPARK_FUSED", "").split(",")):
        key, _, value = item.partition("=")
        if key not in FUSED:
            raise ValueError(f"unknown SPARK_FUSED switch {key!r}")
        FUSED[key] = value.strip().lower() not in ("0", "false", "off", "")
    BF16_FORWARD_LAYERS = int(os.environ.get("SPARK_BF16_FWD_LAYERS", BF16_FORWARD_LAYERS))
    if not _REFERENCE:
        _REFERENCE["attention"], _REFERENCE["ffn"] = SparkAttention.forward, SparkFeedForward.forward
        _REFERENCE["block_init"] = SparkBlock.__init__
        _REFERENCE["clear_cache"] = BitLinear.clear_fp8_weight_cache
    SparkAttention.forward, SparkFeedForward.forward = attention_forward, feed_forward
    SparkBlock.__init__ = _block_init
    BitLinear.clear_fp8_weight_cache = _clear_weight_cache


def uninstall():
    from terminus.model import BitLinear
    from terminus.spark import SparkAttention, SparkBlock, SparkFeedForward

    if _REFERENCE:
        SparkAttention.forward, SparkFeedForward.forward = _REFERENCE["attention"], _REFERENCE["ffn"]
        SparkBlock.__init__ = _REFERENCE["block_init"]
        BitLinear.clear_fp8_weight_cache = _REFERENCE["clear_cache"]
