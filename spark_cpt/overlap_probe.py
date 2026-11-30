"""Does an FP8 wgrad GEMM overlap with Spark's hd256 attention backward on a second stream?

Times the AITER CK varlen backward (local and global layer, full 4096-token documents), the TE
block-scaled wgrad GEMMs of o_proj and gate_up, and the pairs launched concurrently on two streams.
"""
from __future__ import annotations

import json

import torch

from production.amd import backend
from spark_cpt.attn_bwd_probe import attend, inputs
from spark_cpt.fp8_fusion_check import elapsed


def wgrad_operands(n, k, rows=65536):
    generator = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn((rows, k), generator=generator, device="cuda").to(torch.bfloat16)
    g = torch.randn((rows, n), generator=generator, device="cuda").to(torch.bfloat16)
    xt = backend.quantize_directions(x, rowwise=False, transposed=True)[1]
    gt = backend.quantize_directions(g, rowwise=False, transposed=True, eps=0.0)[1]
    return lambda: backend.gemm(gt, xt, backend="rocm_fp8_te", rhs_group_size=1, out_dtype=torch.float32,
                                role="wgrad", weight_shape=(n, k))


def main():
    side = torch.cuda.Stream()
    gemms = {"o_wgrad": wgrad_operands(2048, 2048), "gate_up_wgrad": wgrad_operands(13312, 2048),
             "down_wgrad": wgrad_operands(2048, 6656)}
    for window in (512, None):
        lengths = [4096] * 16
        q, k, v, grad, cu = inputs(lengths, 1)
        qg, kg, vg = (x.clone().requires_grad_(True) for x in (q, k, v))
        out = attend(qg, kg, vg, cu, 4096, window, True)

        def attention_bwd():
            torch.autograd.grad(out, (qg, kg, vg), grad, retain_graph=True)

        row = {"window": window, "attention_bwd": elapsed(attention_bwd)}
        for name, gemm in gemms.items():
            row[name] = elapsed(gemm)

            def both():
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    gemm()
                attention_bwd()
                torch.cuda.current_stream().wait_stream(side)

            row[f"attention+{name}"] = elapsed(both)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
