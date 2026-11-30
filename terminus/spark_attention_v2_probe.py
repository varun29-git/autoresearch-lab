"""Benchmark and validate Spark attention V2 against V1 and PyTorch SDPA.

Run on the MI300X cluster environment:
    PYTHONPATH=$PWD python terminus/spark_attention_v2_probe.py

The default cases are 65,536 tokens packed as 16 documents of 4,096, GQA 8/2,
BF16, head dims 64/128/256, and global/local-512 causal attention. Reference
validation is performed one document at a time to avoid retaining a packed
full-size autograd graph.
"""
from __future__ import annotations

import argparse
import math
import statistics

import torch
import torch.nn.functional as F

import terminus.spark_attention as old
import terminus.spark_attention_v2 as new


def _inputs(head_dim, documents, seqlen, heads, kv_heads, seed):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(seed)
    total = documents * seqlen

    def make(shape):
        return (torch.randn(shape, generator=generator, device=device, dtype=torch.float32) * 0.1).to(
            torch.bfloat16
        )

    q = make((total, heads, head_dim))
    k = make((total, kv_heads, head_dim))
    v = make((total, kv_heads, head_dim))
    grad = make((total, heads, head_dim))
    cu = torch.arange(0, total + 1, seqlen, device=device, dtype=torch.int32)
    return q, k, v, grad, cu


def _elapsed_ms(function, warmup, repetitions):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return min(samples), statistics.fmean(samples)


def _configs(module, head_dim):
    if module is new:
        return module._TILE_CONFIGS[head_dim]
    block_m, block_n, warps = module._tile_config(head_dim)
    config = (block_m, block_n, warps, 2)
    return config, config, config


def _backward_stage_functions(
    module, q, k, v, out, lse, grad, cu_q, cu_k, max_q, max_k, left, right, causal,
):
    total_q, heads, head_dim = q.shape
    kv_heads = k.shape[1]
    dq = torch.empty_like(q, memory_format=torch.contiguous_format)
    dk = torch.empty_like(k, memory_format=torch.contiguous_format)
    dv = torch.empty_like(v, memory_format=torch.contiguous_format)
    delta = torch.empty_like(lse)
    _, dq_config, dkdv_config = _configs(module, head_dim)
    scale = 1.0 / math.sqrt(head_dim)

    dq_m, dq_n, dq_warps, dq_stages = dq_config
    grid_q = (module.triton.cdiv(max_q, dq_m), cu_q.numel() - 1, heads)

    def launch_delta():
        module._spark_delta[grid_q](
            out, grad, delta, cu_q,
            out.stride(0), out.stride(1), grad.stride(0), grad.stride(1), total_q,
            head_dim, dq_m, num_warps=dq_warps, num_stages=dq_stages, enable_fp_fusion=False,
        )

    def launch_dq():
        module._spark_bwd_dq[grid_q](
            q, k, v, grad, out, lse, delta, dq, cu_q, cu_k,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            grad.stride(0), grad.stride(1), out.stride(0), out.stride(1),
            dq.stride(0), dq.stride(1), total_q, scale,
            heads, kv_heads, head_dim, dq_m, dq_n, causal, left, right,
            num_warps=dq_warps, num_stages=dq_stages, enable_fp_fusion=False,
        )

    dkdv_m, dkdv_n, dkdv_warps, dkdv_stages = dkdv_config
    grid_k = (module.triton.cdiv(max_k, dkdv_n), cu_k.numel() - 1, kv_heads)

    def launch_dkdv():
        module._spark_bwd_dkdv[grid_k](
            q, k, v, grad, out, lse, delta, dk, dv, cu_q, cu_k,
            q.stride(0), q.stride(1), k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            grad.stride(0), grad.stride(1), out.stride(0), out.stride(1),
            dk.stride(0), dk.stride(1), dv.stride(0), dv.stride(1),
            total_q, scale, heads, kv_heads, head_dim,
            dkdv_m, dkdv_n, causal, left, right,
            num_warps=dkdv_warps, num_stages=dkdv_stages, enable_fp_fusion=False,
        )

    launch_delta()
    torch.cuda.synchronize()
    return {"delta": launch_delta, "dq": launch_dq, "dkdv": launch_dkdv}


def _check_reference(q, k, v, grad, cu, out, gradients, seqlen, window):
    dq, dk, dv = gradients
    left, _ = window
    mask = None
    if left >= 0:
        positions = torch.arange(seqlen, device=q.device)
        distance = positions[:, None] - positions[None, :]
        mask = (distance >= 0) & (distance <= left)
    for doc in range(cu.numel() - 1):
        start = doc * seqlen
        end = start + seqlen
        query = q[start:end].transpose(0, 1).unsqueeze(0).contiguous().detach().requires_grad_()
        key = k[start:end].transpose(0, 1).unsqueeze(0).contiguous().detach().requires_grad_()
        value = v[start:end].transpose(0, 1).unsqueeze(0).contiguous().detach().requires_grad_()
        expected = F.scaled_dot_product_attention(
            query, key, value, attn_mask=mask, is_causal=mask is None,
            enable_gqa=query.shape[1] != key.shape[1],
        )
        actual = out[start:end].transpose(0, 1).unsqueeze(0)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
        expected.backward(grad[start:end].transpose(0, 1).unsqueeze(0))
        for actual_gradient, expected_gradient in zip(
            (dq[start:end], dk[start:end], dv[start:end]),
            (query.grad, key.grad, value.grad),
        ):
            torch.testing.assert_close(
                actual_gradient.transpose(0, 1).unsqueeze(0), expected_gradient,
                rtol=3e-2, atol=3e-3,
            )
        del query, key, value, expected, actual


def _format_timing(timing):
    return f"{timing[0]:8.3f}/{timing[1]:8.3f}"


def _run_case(module, q, k, v, grad, cu, seqlen, window, warmup, repetitions, stages):
    causal = True

    def forward():
        return module.spark_varlen_attn(
            q, k, v, cu, cu, seqlen, seqlen, causal=causal, window_size=window,
        )

    out, lse = forward()

    def backward():
        return module.spark_varlen_attn_backward(
            q, k, v, out, lse, grad, cu, cu, seqlen, seqlen,
            causal=causal, window_size=window,
        )

    def forward_backward():
        current_out, current_lse = forward()
        return module.spark_varlen_attn_backward(
            q, k, v, current_out, current_lse, grad, cu, cu, seqlen, seqlen,
            causal=causal, window_size=window,
        )

    timings = {
        "fwd": _elapsed_ms(forward, warmup, repetitions),
        "bwd": _elapsed_ms(backward, warmup, repetitions),
        "fwd+bwd": _elapsed_ms(forward_backward, warmup, repetitions),
    }
    if stages:
        left, right = window
        launches = _backward_stage_functions(
            module, q, k, v, out, lse, grad, cu, cu,
            seqlen, seqlen, left, right, causal,
        )
        for name, launch in launches.items():
            timings[name] = _elapsed_ms(launch, warmup, repetitions)
    gradients = backward()
    torch.cuda.synchronize()
    return out, gradients, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-dims", type=int, nargs="+", default=[64, 128, 256], choices=[64, 128, 256])
    parser.add_argument("--windows", nargs="+", default=["global", "local512"], choices=["global", "local512"])
    parser.add_argument("--documents", type=int, default=16)
    parser.add_argument("--seqlen", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--skip-stages", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("this probe requires a Triton-compatible CUDA/ROCm GPU")
    if old.triton is None or new.triton is None:
        raise RuntimeError("this probe requires Triton")
    if args.documents < 1 or args.seqlen < 1 or args.heads < 1 or args.kv_heads < 1:
        raise ValueError("production dimensions must be positive")
    if args.warmup < 0 or args.repetitions < 1:
        raise ValueError("warmup must be nonnegative and repetitions must be positive")

    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__} triton={new.triton.__version__}")
    print(
        f"tokens={args.documents * args.seqlen} documents={args.documents} seqlen={args.seqlen} "
        f"GQA={args.heads}/{args.kv_heads} dtype=bf16 warmup={args.warmup} reps={args.repetitions}"
    )
    print("timings are min/mean milliseconds; fwd+bwd includes allocations and all backward kernels")
    failures = []
    for head_dim in args.head_dims:
        for window_name in args.windows:
            window = (-1, -1) if window_name == "global" else (511, 0)
            label = f"hd{head_dim} {window_name}"
            print(f"\n[{label}]", flush=True)
            q, k, v, grad, cu = _inputs(
                head_dim, args.documents, args.seqlen, args.heads, args.kv_heads,
                args.seed + head_dim + (0 if window_name == "global" else 1000),
            )
            results = {}
            for name, module in (("OLD", old), ("NEW", new)):
                try:
                    out, gradients, timings = _run_case(
                        module, q, k, v, grad, cu, args.seqlen, window,
                        args.warmup, args.repetitions, not args.skip_stages,
                    )
                    results[name] = (out, gradients, timings)
                    fields = " ".join(f"{key}={_format_timing(value)}" for key, value in timings.items())
                    print(f"{name} {fields}", flush=True)
                except Exception as error:
                    failures.append(f"{label} {name} execution: {error}")
                    print(f"{name} execution FAILED: {error}", flush=True)
                    break
            if len(results) == 2:
                old_total = results["OLD"][2]["fwd+bwd"][0]
                new_total = results["NEW"][2]["fwd+bwd"][0]
                print(f"speedup fwd+bwd min={old_total / new_total:.3f}x", flush=True)
                if not args.skip_reference:
                    try:
                        _check_reference(
                            q, k, v, grad, cu, results["NEW"][0], results["NEW"][1],
                            args.seqlen, window,
                        )
                        print("NEW vs SDPA reference: PASS (out 2e-2/2e-3, gradients 3e-2/3e-3)", flush=True)
                    except Exception as error:
                        failures.append(f"{label} NEW reference: {error}")
                        print(f"NEW vs SDPA reference: FAILED: {error}", flush=True)
            del q, k, v, grad, cu, results
            torch.cuda.empty_cache()
    if failures:
        print("\nFailures:", flush=True)
        for failure in failures:
            print(f"- {failure}", flush=True)
        raise SystemExit(1)
    print("\nAll requested cases passed.", flush=True)


if __name__ == "__main__":
    main()
