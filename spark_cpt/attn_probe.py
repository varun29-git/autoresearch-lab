"""Compare Spark attention kernels at head_dim 256 on packed documents.

Backends: AITER CK varlen, AITER's Triton varlen, and the Triton kernel in
``terminus.spark_attention_v2``. Each is checked per document against PyTorch
SDPA in FP32 on irregular document lengths, then timed for forward and
forward+backward on whole 4096-token documents and on a realistic packed mix.
Shapes match Spark-X2.6-1.7B: GQA 8/2, BF16, window 512 including the query.
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch
import torch.nn.functional as F

CHECK_LENGTHS = (4096, 1, 63, 511, 512, 513, 1000, 1531, 2903)


def make_inputs(lengths, heads, kv_heads, head_dim, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    total = sum(lengths)

    def make(*shape):
        return (torch.randn(shape, generator=generator, device="cuda") * 0.5).to(torch.bfloat16)

    q, k, v = make(total, heads, head_dim), make(total, kv_heads, head_dim), make(total, kv_heads, head_dim)
    grad = make(total, heads, head_dim)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    return q, k, v, grad, cu


def packed_lengths(rows, seqlen, seed):
    """Documents cut into ``rows`` rows of ``seqlen`` tokens, log-normal lengths around 1k tokens."""
    generator = torch.Generator().manual_seed(seed)
    lengths = []
    for _ in range(rows):
        left = seqlen
        while left:
            length = int(torch.empty(1).log_normal_(6.5, 1.0, generator=generator).clamp(16, seqlen).item())
            lengths.append(min(length, left))
            left -= lengths[-1]
    return lengths


def reference(q, k, v, window):
    length, heads, _ = q.shape
    repeat = heads // k.shape[1]
    qf, kf, vf = (x.float().transpose(0, 1) for x in (q, k, v))
    kf, vf = kf.repeat_interleave(repeat, 0), vf.repeat_interleave(repeat, 0)
    row = torch.arange(length, device=q.device)[:, None]
    col = torch.arange(length, device=q.device)[None, :]
    allowed = col <= row
    if window is not None:
        allowed &= row - col < window
    out = F.scaled_dot_product_attention(qf, kf, vf, attn_mask=allowed)
    return out.transpose(0, 1)


def backend_fn(name, window):
    flash_window = (-1, -1) if window is None else (window - 1, 0)
    if name == "aiter":
        from aiter.ops.mha import flash_attn_varlen_func

        def run(q, k, v, cu, max_len):
            out = flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len, causal=True,
                                         window_size=flash_window, return_lse=torch.is_grad_enabled())
            return out[0] if isinstance(out, tuple) else out
        return run
    if name == "aiter_triton":
        from aiter.ops.triton.attention.mha import flash_attn_varlen_func

        def run(q, k, v, cu, max_len):
            out = flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len, causal=True,
                                         window_size=flash_window)
            return out[0] if isinstance(out, tuple) else out
        return run
    if name == "triton_v2":
        from terminus.spark_attention_v2 import spark_varlen_attn

        def run(q, k, v, cu, max_len):
            return spark_varlen_attn(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_len,
                                     max_seqlen_k=max_len, causal=True, window_size=flash_window)[0]
        return run
    raise ValueError(name)


def elapsed_ms(function, warmup, repetitions):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repetitions):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return round(min(samples), 3), round(statistics.fmean(samples), 3)


def relative(got, want):
    return (got.float() - want).abs().max().item() / max(want.abs().max().item(), 1e-6)


def check(run, window, heads, kv_heads, head_dim):
    """Worst relative error per tensor; rows past the first 1024 of a document are scored on their own
    scale so a kernel that ignores the window cannot hide behind large early-row values."""
    q, k, v, grad, cu = make_inputs(CHECK_LENGTHS, heads, kv_heads, head_dim, seed=7)
    q, k, v = (x.requires_grad_(True) for x in (q, k, v))
    out = run(q, k, v, cu, max(CHECK_LENGTHS))
    out.backward(grad)
    worst = {}
    for doc, length in enumerate(CHECK_LENGTHS):
        span = slice(cu[doc].item(), cu[doc + 1].item())
        qd, kd, vd = (x.detach()[span].clone().requires_grad_(True) for x in (q, k, v))
        ref = reference(qd, kd, vd, window)
        ref.backward(grad[span].float())
        pairs = {"out": (out[span], ref), "dq": (q.grad[span], qd.grad), "dk": (k.grad[span], kd.grad),
                 "dv": (v.grad[span], vd.grad)}
        regions = [slice(0, min(length, 1024))] + ([slice(1024, length)] if length > 1024 else [])
        for key, (got, want) in pairs.items():
            for region in regions:
                worst[key] = max(worst.get(key, 0.0), relative(got[region], want[region]))
    if not all(torch.isfinite(x.grad).all() for x in (q, k, v)):
        worst["nonfinite_grad"] = True
    return {key: round(value, 5) if isinstance(value, float) else value for key, value in worst.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backends", default="triton_v2,aiter,aiter_triton")
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--seqlen", type=int, default=4096)
    parser.add_argument("--head-dim", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    heads, kv_heads = 8, 2
    layouts = {"full_docs": [args.seqlen] * args.rows, "packed": packed_lengths(args.rows, args.seqlen, 3)}
    print(json.dumps({"packed_docs": len(layouts["packed"]),
                      "packed_mean_len": round(statistics.fmean(layouts["packed"]), 1)}), flush=True)
    for window in (None, 512):
        for name in args.backends.split(","):
            row = {"backend": name, "window": window, "head_dim": args.head_dim}
            try:
                run = backend_fn(name, window)
                row["max_rel_error"] = check(run, window, heads, kv_heads, args.head_dim)
                for layout, lengths in layouts.items():
                    q, k, v, grad, cu = make_inputs(lengths, heads, kv_heads, args.head_dim, 1)
                    max_len = max(lengths)
                    with torch.no_grad():
                        row[f"{layout}_fwd_ms"] = elapsed_ms(lambda: run(q, k, v, cu, max_len),
                                                             args.warmup, args.reps)
                    qg, kg, vg = (x.clone().requires_grad_(True) for x in (q, k, v))

                    def step():
                        run(qg, kg, vg, cu, max_len).backward(grad)
                    row[f"{layout}_fwd_bwd_ms"] = elapsed_ms(step, args.warmup, args.reps)
            except Exception as error:  # report and continue with the other backends
                row["error"] = f"{type(error).__name__}: {error}"[:600]
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
