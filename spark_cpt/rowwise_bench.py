"""Rowwise-scaled FP8 GEMMs (hipBLASLt via torch._scaled_mm: one scale per token row of A, one per output
column of B) at Spark's forward and input-gradient shapes, against the 128-block TE GEMMs and BF16."""
from __future__ import annotations

import argparse
import json

import torch

from production.amd import backend
from spark_cpt.gemm_bench import PROJECTIONS, timed

FP8 = torch.float8_e4m3fnuz
LIMIT = 240.0


def rowwise(x):
    """Per-row FNUZ codes and FP32 scales of a 2-D tensor (scale = amax / 240)."""
    scale = x.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / LIMIT
    return (x.float() / scale).clamp(-LIMIT, LIMIT).to(FP8), scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=65536)
    args = parser.parse_args()
    torch.manual_seed(0)
    m = args.tokens
    for name, (n, k) in PROJECTIONS.items():
        x = (torch.randn(m, k, device="cuda") * 2).bfloat16()
        g = (torch.randn(m, n, device="cuda") * 1e-3).bfloat16()
        w = torch.randn(n, k, device="cuda") * 0.02
        xq, xs = rowwise(x)
        gq, gs = rowwise(g)
        wq, ws = rowwise(w)                # forward B = W^T: one scale per output channel
        wtq, wts = rowwise(w.T.contiguous())  # dgrad B = W: one scale per input channel
        cases = {
            "fprop": (lambda: torch._scaled_mm(xq, wq.T, scale_a=xs, scale_b=ws.T, out_dtype=torch.bfloat16),
                      lambda: x.float() @ w.T, (m, n, k)),
            "dgrad": (lambda: torch._scaled_mm(gq, wtq.T, scale_a=gs, scale_b=wts.T, out_dtype=torch.bfloat16),
                      lambda: g.float() @ w, (m, k, n)),
        }
        for role, (call, exact, (mm, nn, kk)) in cases.items():
            row = {"projection": name, "role": role, "shape_mnk": [mm, nn, kk]}
            try:
                out = call()
                want = exact()
                row["rel_vs_fp32"] = round(((out.float() - want).norm() / want.norm()).item(), 5)
                row["ms"] = round(timed(call, 5, 20), 4)
                row["tflops"] = round(2 * mm * nn * kk / row["ms"] / 1e9)
            except Exception as error:  # noqa: BLE001 - report unsupported layouts instead of stopping
                row["error"] = repr(error)[:300]
            print(json.dumps(row), flush=True)
        del x, g, w, xq, gq, wq, wtq
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
