"""Which 128x128 dual-quantization structure is fastest on gfx942 at Spark shapes.

Times ``fp8_kernels.quantize_both`` and the bit-exact ``fp8_kernels_v2`` variants on BF16 inputs of
65536 rows and Spark widths, and checks each against the reference bit for bit.
"""
from __future__ import annotations

import json

import torch

from production.amd.fp8_kernels import quantize_both
from production.amd.fp8_kernels_v2 import quantize_both_v2
from spark_cpt.fp8_fusion_check import elapsed, same


def main():
    generator = torch.Generator(device="cuda").manual_seed(0)
    variants = {"reference": lambda x: quantize_both(x, eps=0.0)}
    for warps in (4, 8):
        variants[f"hold_w{warps}"] = lambda x, w=warps: quantize_both_v2(x, eps=0.0, variant="hold", num_warps=w)
        for chunk in (16, 32, 64):
            variants[f"strip{chunk}_w{warps}"] = (lambda x, c=chunk, w=warps:
                                                   quantize_both_v2(x, eps=0.0, variant="strip", chunk=c, num_warps=w))
    for programs in (1216, 2432, 4864):
        variants[f"persistent32_p{programs}"] = (lambda x, p=programs:
                                                 quantize_both_v2(x, eps=0.0, variant="persistent", chunk=32,
                                                                  num_warps=4, programs=p))
    for width in (2048, 6656, 13312):
        x = torch.randn((65536, width), generator=generator, device="cuda").to(torch.bfloat16)
        want = quantize_both(x, eps=0.0)
        gigabytes = x.numel() * 4 / 1e9
        row = {"width": width}
        for name, function in variants.items():
            try:
                diff = same(function(x), want)
                ms = elapsed(lambda: function(x))
                row[name] = {"ms": ms, "TBps": round(gigabytes / ms, 2), "exact": all(v == 0 for v in diff.values())}
            except Exception as error:
                row[name] = f"{type(error).__name__}: {error}"[:200]
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
