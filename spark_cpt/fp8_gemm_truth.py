"""Accuracy of each ROCm block-scaled FP8 GEMM role against FP32 at Spark shapes.

fprop y = x W^T, dgrad dx = g W, wgrad dW = g^T x, computed from the same operands DenseFP8 builds
(activation rows, transposed weight blocks, column codes for wgrad), per backend, versus FP32 matmuls of
the BF16 inputs. Also the full ``backend.linear`` autograd against ``F.linear`` in FP32. Block-scaled E4M3
should land at a few percent relative error; anything near or above 1 is a layout/scale bug.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

from production.amd import backend

SHAPES = {"qkv": (3072, 2048), "o": (2048, 2048), "gate_up": (13312, 2048), "down": (2048, 6656)}


def rel(got, want):
    got, want = got.float(), want.float()
    return round(((got - want).norm() / want.norm()).item(), 5)


def operands(rows, n, k, generator):
    x = torch.randn((rows, k), generator=generator, device="cuda").to(torch.bfloat16)
    g = (torch.randn((rows, n), generator=generator, device="cuda") * 1e-3).to(torch.bfloat16)
    w = torch.randn((n, k), generator=generator, device="cuda") * 0.02
    return x, g, w


def main():
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows = 8192
    for name, (n, k) in SHAPES.items():
        x, g, w = operands(rows, n, k, generator)
        xf, gf, wf = x.float(), g.float(), w.to(torch.bfloat16).float()
        want = {"fprop": xf @ wf.T, "dgrad": gf @ wf, "wgrad": gf.T @ xf}
        (xr, xt) = backend.quantize_directions(x, transposed=True)
        (gr, gt) = backend.quantize_directions(g, transposed=True, eps=0.0)
        wp, wt = backend.quantize_weight(w, transposed=True)
        row = {"shape": name}
        for b in ("rocm_fp8_te", "rocm_fp8_triton"):
            try:
                got = {"fprop": backend.gemm(xr, wp, backend=b, role="forward", weight_shape=w.shape),
                       "dgrad": backend.gemm(gr, wt, backend=b, role="dgrad", weight_shape=w.shape),
                       "wgrad": backend.gemm(gt, xt, backend=b, rhs_group_size=1, out_dtype=torch.float32,
                                             role="wgrad", weight_shape=w.shape)}
                row[b] = {role: (rel(got[role], want[role]) if got[role].shape == want[role].shape
                                 else f"shape {tuple(got[role].shape)} vs {tuple(want[role].shape)}")
                          for role in want}
            except Exception as error:
                row[b] = f"{type(error).__name__}: {error}"[:300]
        xa = x.clone().requires_grad_(True)
        wa = w.clone().requires_grad_(True)
        y = backend.linear(xa, wa, backend="rocm_fp8_te")
        y.backward(g)
        xb = xf.clone().requires_grad_(True)
        wb = wf.clone().requires_grad_(True)
        yb = F.linear(xb, wb)
        yb.backward(gf)
        row["linear_autograd"] = {"y": rel(y, yb), "dx": rel(xa.grad, xb.grad), "dw": rel(wa.grad, wb.grad),
                                  "dx_norm_ratio": round((xa.grad.float().norm() / xb.grad.norm()).item(), 4),
                                  "dw_norm_ratio": round((wa.grad.float().norm() / wb.grad.norm()).item(), 4)}
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
