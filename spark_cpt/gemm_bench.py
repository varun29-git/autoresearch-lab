"""Spark FP8 GEMMs per projection and role: every 128-block backend the dispatch table can choose.

Operands come from the production quantizers, so each candidate multiplies the identical FP8
codes and scales. Output agreement is reported against ROCm TE, the current default.
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch

from production.amd import backend

PROJECTIONS = {"qkv": (3072, 2048), "o": (2048, 2048), "gate_up": (13312, 2048), "down": (2048, 6656)}
DENSE = ("rocm_fp8_te", "rocm_fp8", "rocm_fp8_bpreshuffle", "rocm_fp8_triton")
WGRAD = (("rocm_fp8_te", 1), ("rocm_fp8_triton", 1), ("rocm_fp8_triton", 2), ("rocm_fp8_triton", 4),
         ("rocm_fp8_triton", 8))


def timed(call, warmup, iterations):
    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    times = []
    for _ in range(iterations):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def agreement(got, want):
    got, want = got.float(), want.float()
    return ((got - want).norm() / want.norm()).item()


def bf16_rows(m, warmup, iterations):
    """The same three roles as plain BF16 hipBLASLt GEMMs (wgrad from the transposed view, no copy), with
    FP32-output wgrad when ``torch.mm`` offers ``out_dtype``."""
    rows = []
    for name, (n, k) in PROJECTIONS.items():
        x = (torch.randn(m, k, device="cuda") * 2).bfloat16()
        g = (torch.randn(m, n, device="cuda") * 1e-3).bfloat16()
        w = (torch.randn(n, k, device="cuda") * 0.02).bfloat16()
        cases = {"fprop": (lambda: x @ w.T, (m, n, k)), "dgrad": (lambda: g @ w, (m, k, n)),
                 "wgrad": (lambda: g.T @ x, (n, k, m))}
        try:
            torch.mm(g.T, x, out_dtype=torch.float32)
            cases["wgrad_fp32_out"] = (lambda: torch.mm(g.T, x, out_dtype=torch.float32), (n, k, m))
        except (TypeError, RuntimeError):
            pass
        for role, (call, (mm, nn, kk)) in cases.items():
            ms = timed(call, warmup, iterations)
            row = {"projection": name, "role": role, "backend": "bf16_hipblaslt", "shape_mnk": [mm, nn, kk],
                   "ms": ms, "tflops": 2 * mm * nn * kk / ms / 1e9}
            rows.append(row)
            print(json.dumps(row), flush=True)
        del x, g, w
        torch.cuda.empty_cache()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=65536)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--bf16", action="store_true", help="also time plain BF16 GEMMs for every role")
    args = parser.parse_args()
    torch.manual_seed(0)
    m = args.tokens
    if args.bf16:
        bf16_rows(m, args.warmup, args.iterations)
    rows = []
    for name, (n, k) in PROJECTIONS.items():
        x = (torch.randn(m, k, device="cuda") * 2).bfloat16()
        g = (torch.randn(m, n, device="cuda") * 1e-3).bfloat16()
        w = torch.randn(n, k, device="cuda") * 0.02
        (x_rows, x_cols) = backend.quantize_directions(x, transposed=True)
        (g_rows, g_cols) = backend.quantize_directions(g, transposed=True, eps=0.0)
        w_rows, w_cols = backend.quantize_weight(w, transposed=True)
        cases = {"fprop": (x_rows, w_rows, 128, torch.bfloat16, (m, n, k)),
                 "dgrad": (g_rows, w_cols, 128, torch.bfloat16, (m, k, n)),
                 "wgrad": (g_cols, x_cols, 1, torch.float32, (n, k, m))}
        for role, (lhs, rhs, group, dtype, (mm, nn, kk)) in cases.items():
            flops = 2 * mm * nn * kk
            choices = WGRAD if role == "wgrad" else [(b, 1) for b in DENSE]
            reference = None
            for name_backend, splits in choices:
                def call():
                    return backend.gemm(lhs, rhs, backend=name_backend, rhs_group_size=group, out_dtype=dtype,
                                        splits=splits, role=role, weight_shape=w.shape)
                row = {"projection": name, "role": role, "backend": name_backend, "splits": splits,
                       "shape_mnk": [mm, nn, kk]}
                try:
                    out = call()
                    if reference is None:
                        reference = out
                    row["rel_vs_te"] = agreement(out, reference)
                    row["ms"] = timed(call, args.warmup, args.iterations)
                    row["tflops"] = flops / row["ms"] / 1e9
                except Exception as error:  # noqa: BLE001 - unsupported combinations are reported, not fatal
                    row["error"] = repr(error)[:200]
                rows.append(row)
                print(json.dumps(row), flush=True)
                torch.cuda.empty_cache()
    best = {}
    for row in rows:
        if "ms" in row and row["rel_vs_te"] < 1e-3:
            key = (row["projection"], row["role"])
            if key not in best or row["ms"] < best[key]["ms"]:
                best[key] = row
    te = {(r["projection"], r["role"]): r["ms"] for r in rows if r["backend"] == "rocm_fp8_te" and "ms" in r}
    total_te = sum(te.values())
    total_best = sum(r["ms"] for r in best.values())
    print(json.dumps({"layer_ms_te": total_te, "layer_ms_best": total_best,
                      "best": {f"{p}.{r}": [v["backend"], v["splits"], round(v["ms"], 3)] for (p, r), v in best.items()}}))


if __name__ == "__main__":
    main()
