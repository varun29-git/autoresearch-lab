"""Is the dual FNUZ quantizer bound by its IEEE divisions, and is Markstein division bit-exact here?

Variants of the single-pass 128x128 dual quantizer (``fp8_kernels_v2._both_v2_hold`` structure):
``div_rn`` (reference), reciprocal multiply (inexact), Markstein (q = x*r; e = fma(-q, s, x);
q' = fma(e, r, q) with r = div_rn(1, s), which is the correctly rounded quotient whenever the
residual e does not underflow), and no division (speed ceiling, wrong values). Codes are compared
bit for bit with ``quantize_both`` on random, heavy-tailed and adversarial tiles.
"""
from __future__ import annotations

import json

import torch
import triton
import triton.language as tl

from production.amd.fp8_kernels import FP8, FP8_MAX, _scale, quantize_both
from spark_cpt.fp8_fusion_check import elapsed, same


@triton.jit
def _quotient(x, scale, recip, MODE: tl.constexpr):
    if MODE == 0:
        y = tl.div_rn(x, scale)
    elif MODE == 1:
        y = x * recip
    elif MODE == 2:
        q = x * recip
        e = tl.fma(-q, scale, x)
        y = tl.fma(e, recip, q)
    else:
        y = x
    return y


@triton.jit
def _fnuz_mode(x, scale, recip, LIMIT: tl.constexpr, MODE: tl.constexpr):
    y = _quotient(x, scale, recip, MODE)
    finite = (tl.abs(x) < float("inf")) & (tl.abs(y) < float("inf"))
    return tl.where(finite, tl.minimum(tl.maximum(y, -LIMIT), LIMIT), float("nan"))


@triton.jit
def _both_mode(X, CR, SR, CC, SC, M, K, PAD, EPS: tl.constexpr, LIMIT: tl.constexpr, MODE: tl.constexpr):
    rb = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)
    rows = rb * 128 + tl.arange(0, 128)
    cols = cb * 128 + tl.arange(0, 128)
    valid = (rows[:, None] < M) & (cols[None, :] < K)
    x = tl.load(X + rows[:, None] * K + cols[None, :], valid, other=0)
    amplitude = tl.abs(x.to(tl.float32))
    row_scale = _scale(tl.max(amplitude, 1), EPS, LIMIT)
    col_scale = _scale(tl.max(amplitude, 0), EPS, LIMIT)
    row_recip = tl.div_rn(tl.full(row_scale.shape, 1.0, tl.float32), row_scale)
    col_recip = tl.div_rn(tl.full(col_scale.shape, 1.0, tl.float32), col_scale)
    row_codes = _fnuz_mode(x.to(tl.float32), row_scale[:, None], row_recip[:, None], LIMIT, MODE)
    tl.store(CR + rows[:, None] * K + cols[None, :], row_codes.to(CR.dtype.element_ty), valid)
    tl.store(SR + rows + cb * M, row_scale, rows < M)
    col_q = _fnuz_mode(x.to(tl.float32), col_scale[None, :], col_recip[None, :], LIMIT, MODE)
    col_q = tl.trans(col_q.to(CC.dtype.element_ty))
    tl.store(CC + cols[:, None] * PAD + rows[None, :], col_q, (cols[:, None] < K) & (rows[None, :] < PAD))
    tl.store(SC + rb * K + cols, col_scale, cols < K)


def both_mode(values, mode, eps=0.0, warps=4):
    m, k = values.shape
    padded = triton.cdiv(m, 128) * 128
    row_codes = torch.empty((m, k), device=values.device, dtype=FP8)
    row_scales = torch.empty((k // 128, m), device=values.device, dtype=torch.float32).T
    col_codes = torch.empty((k, padded), device=values.device, dtype=FP8)
    col_scales = torch.empty((padded // 128, k), device=values.device, dtype=torch.float32)
    _both_mode[(padded // 128, k // 128)](values, row_codes, row_scales, col_codes, col_scales, m, k, padded,
                                          eps, FP8_MAX, mode, num_warps=warps, enable_fp_fusion=False)
    return (row_codes, row_scales), (col_codes, col_scales.T)


def adversarial(rows, width, generator):
    base = torch.randn((rows, width), generator=generator, device="cuda")
    x = base.clone()
    x[:, :128] = base[:, :128] * 1e-36                       # tiles whose scale hits the FLT_MIN clamp
    x[:, 128:256] = base[:, 128:256] * 1e-30
    x[:, 256:384] = (base[:, 256:384] * 1e-38)                # subnormal-heavy
    x[:128, 384:512] = 0
    x[128:256, 384:512] = -0.0
    x[:, 512:640] = base[:, 512:640] * 3e38 / 4               # near BF16 max
    x[:, 640:768] = torch.randint(-240, 241, (rows, 128), generator=generator, device="cuda").float() / 7
    x[:, 768:896] = base[:, 768:896].exp() * 1e-3             # heavy tails
    return x.to(torch.bfloat16)


def main():
    generator = torch.Generator(device="cuda").manual_seed(0)
    samples = {"gaussian": torch.randn((8192, 4096), generator=generator, device="cuda").to(torch.bfloat16),
               "cauchy": (torch.randn((8192, 4096), generator=generator, device="cuda")
                          / torch.randn((8192, 4096), generator=generator, device="cuda")).clamp(-3e38, 3e38).to(torch.bfloat16),
               "adversarial": adversarial(8192, 1024, generator)}
    for name, x in samples.items():
        want = quantize_both(x, eps=0.0)
        print(json.dumps({"sample": name, "elements": x.numel(),
                          **{f"mode{mode}": same(both_mode(x, mode), want) for mode in (0, 1, 2)}}), flush=True)
    for trial in range(20):
        x = (torch.randn((8192, 4096), generator=generator, device="cuda")
             * torch.exp(torch.randn((8192, 1), generator=generator, device="cuda") * 8)).to(torch.bfloat16)
        diff = same(both_mode(x, 2), quantize_both(x, eps=0.0))
        if any(diff.values()):
            print(json.dumps({"trial": trial, "markstein_mismatch": diff}), flush=True)
    print(json.dumps({"markstein_trials": 20}), flush=True)
    for width in (2048, 13312):
        x = torch.randn((65536, width), generator=generator, device="cuda").to(torch.bfloat16)
        gigabytes = x.numel() * 4 / 1e9
        row = {"width": width, "reference": elapsed(lambda: quantize_both(x, eps=0.0))}
        for mode in (0, 1, 2, 3):
            for warps in (4, 8):
                ms = elapsed(lambda: both_mode(x, mode, warps=warps))
                row[f"mode{mode}_w{warps}"] = [ms, round(gigabytes / ms, 2)]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
