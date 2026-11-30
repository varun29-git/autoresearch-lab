"""Bit-exactness and speed of the FP8-emitting fused kernels in ``spark_cpt.fast_spark``.

Kernel level: every fused kernel against ``quantize_both`` applied to the unfused kernel's BF16 output,
comparing row codes, row scales, column codes (padded lanes included) and column scales bit for bit,
on padded row counts with all-zero tiles and large values. Model level: loss and every parameter
gradient on real packed text with ``FUSED["fp8"]`` (and the side-stream o_proj wgrad) on versus off;
deterministic GEMMs and attention mean they must be identical. The atomic attention backward is scored
by its distance from that baseline. Speed: fused kernel versus unfused kernel + ``quantize_both``.
"""
from __future__ import annotations

import argparse
import json

import torch

from production.amd.fp8_kernels import quantize_both
from spark_cpt import fast_spark
from spark_cpt.fast_spark_check import run_model, text_batch


def bits(tensor):
    return tensor.contiguous().view(torch.uint8) if tensor.element_size() == 1 else tensor.contiguous().view(torch.int32)


def same(got, want):
    (gr, grs), (gc, gcs) = got
    (wr, wrs), (wc, wcs) = want
    out = {}
    for name, a, b in (("row_codes", gr, wr), ("row_scales", grs, wrs), ("col_codes", gc, wc), ("col_scales", gcs, wcs)):
        if a.shape != b.shape or a.stride() != b.stride():
            out[name] = f"layout {tuple(a.shape)}/{a.stride()} vs {tuple(b.shape)}/{b.stride()}"
        else:
            out[name] = int((bits(a) != bits(b)).sum().item())
    return out


def sample(rows, width, generator, scale=1.0):
    x = torch.randn((rows, width), generator=generator, device="cuda") * scale
    x[:128, :128] = 0                       # an all-zero tile
    x[256:260] *= 300                       # large rows
    x[:, 5] = 0                             # a zero column
    return x.to(torch.bfloat16)


def check_kernels(rows):
    generator = torch.Generator(device="cuda").manual_seed(0)
    report = {}
    gate_up = sample(rows, 13312, generator, 2.0)
    report["gelu_fwd"] = same(fast_spark.gelu_mul_fp8(gate_up), quantize_both(fast_spark.gelu_mul(gate_up), eps=1e-5))
    grad = sample(rows, 6656, generator, 0.01)
    ref = gate_up.clone().requires_grad_(True)
    fast_spark.gelu_mul(ref).backward(grad)
    report["gelu_bwd"] = same(fast_spark.gelu_mul_backward_fp8(gate_up, grad), quantize_both(ref.grad, eps=0.0))
    output = sample(rows, 2048, generator).view(rows, 8, 256)
    score = (torch.randn((rows, 8), generator=generator, device="cuda") * 4).to(torch.bfloat16)
    report["gate_fwd"] = same(fast_spark.output_gate_fp8(output, score),
                              quantize_both(fast_spark.output_gate(output, score), eps=1e-5))
    return report


def elapsed(function, reps=20):
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(reps):
        function()
    end.record()
    end.synchronize()
    return round(start.elapsed_time(end) / reps, 3)


def time_kernels(rows=65536):
    generator = torch.Generator(device="cuda").manual_seed(1)
    gate_up = torch.randn((rows, 13312), generator=generator, device="cuda").to(torch.bfloat16)
    grad = torch.randn((rows, 6656), generator=generator, device="cuda").to(torch.bfloat16)
    output = torch.randn((rows, 8, 256), generator=generator, device="cuda").to(torch.bfloat16)
    score = torch.randn((rows, 8), generator=generator, device="cuda").to(torch.bfloat16)

    def gelu_bwd_unfused():
        d = torch.empty_like(gate_up)
        fast_spark._gelu_mul_backward_kernel[(rows // 32, 6656 // 128)](gate_up, grad, d, rows, N=6656, BLOCK_M=32,
                                                                       BLOCK_N=128, num_warps=4)
        quantize_both(d, eps=0.0)

    return {
        "gelu_fwd": {"unfused": elapsed(lambda: quantize_both(fast_spark.gelu_mul(gate_up))),
                     "fused": elapsed(lambda: fast_spark.gelu_mul_fp8(gate_up))},
        "gelu_bwd": {"unfused": elapsed(gelu_bwd_unfused), "fused": elapsed(lambda: fast_spark.gelu_mul_backward_fp8(gate_up, grad))},
        "gate_fwd": {"unfused": elapsed(lambda: quantize_both(fast_spark.output_gate(output, score))),
                     "fused": elapsed(lambda: fast_spark.output_gate_fp8(output, score))},
    }


def fp32_truth(checkpoint, tokens, targets, layout):
    """All-FP32 model with exact SDPA attention and plain linears, as in fast_spark_check."""
    import terminus.kernels
    import terminus.spark as spark
    from spark_cpt.fast_spark_check import PLAIN

    spark.attention = terminus.kernels.attention
    exact = spark.load_spark_x26(checkpoint, device="cuda", dtype=torch.float32, attention_backend="sdpa_reference",
                                 linear_backend="torch", max_seq_len=4096, vocab_size=65536, residual_dtype="fp32",
                                 loss_backend="checkpoint", **PLAIN).train()
    fast_spark.uninstall()
    loss, grads = run_model(exact, tokens, targets, layout, autocast=False)
    del exact
    torch.cuda.empty_cache()
    return loss, grads


def distance(grads, reference):
    flat = torch.cat([grads[n].flatten() for n in reference])
    want = torch.cat([reference[n].flatten() for n in reference])
    return {"rel": round(((flat - want).norm() / want.norm()).item(), 5),
            "cos": round(torch.nn.functional.cosine_similarity(flat, want, dim=0).item(), 6)}


def check_model(checkpoint, text, batch, seed, truth=False):
    import production.amd.attention
    import terminus.spark as spark

    tokens, targets, layout = text_batch(text, f"{checkpoint}/tokenizer.json", batch, 4096, seed)
    truth_loss, truth_grads = fp32_truth(checkpoint, tokens, targets, layout) if truth else (None, None)
    spark.attention = production.amd.attention.attention
    model = spark.load_spark_x26(checkpoint, device="cuda", dtype=torch.float32, attention_backend="rocm_aiter",
                                 linear_backend="rocm_fp8_te", max_seq_len=4096, vocab_size=65536,
                                 fused_fp8_producers=True, fp8_cache_weights=True).train()
    fast_spark.install()
    fast_spark.FUSED.update(rope=True, gate=True, gelu=True, fp8=False, atomic_bwd=False, overlap_o_wgrad=False)
    base_loss, base = run_model(model, tokens, targets, layout)
    again_loss, again = run_model(model, tokens, targets, layout)
    report = {"loss_unfused": base_loss, "loss_unfused_repeat": again_loss, "params": len(base),
              "repeat_nonidentical": [name for name in base if not torch.equal(again[name], base[name])][:5]}
    if truth_grads is not None:
        report["truth_loss"] = truth_loss
        report["unfused_vs_truth"] = distance(base, truth_grads)
    del again
    variants = (("fp8", dict(fp8=True)), ("fp8_overlap", dict(fp8=True, overlap_o_wgrad=True)),
                ("fp8_overlap_atomic", dict(fp8=True, overlap_o_wgrad=True, atomic_bwd=True)),
                ("fp8_overlap_atomic_repeat", dict(fp8=True, overlap_o_wgrad=True, atomic_bwd=True)),
                ("reference_rope_noise_floor", dict(rope=False)))
    for name, switches in variants:
        fast_spark.FUSED.update({"rope": True, "fp8": False, "atomic_bwd": False, "overlap_o_wgrad": False, **switches})
        loss, grads = run_model(model, tokens, targets, layout)
        differ = [n for n in base if n not in grads or not torch.equal(grads[n], base[n])]
        flat = torch.cat([grads[n].flatten() for n in base])
        flat_base = torch.cat([base[n].flatten() for n in base])
        report[name] = {"loss": loss, "nonidentical": len(differ), "examples": differ[:4],
                        "finite": bool(torch.isfinite(flat).all()),
                        "global_rel": ((flat - flat_base).norm() / flat_base.norm()).item(),
                        "worst_rel": max((((grads[n] - base[n]).norm() / base[n].norm().clamp_min(1e-30)).item(), n)
                                         for n in base)}
        if truth_grads is not None:
            report[name]["vs_truth"] = distance(grads, truth_grads)
        del grads, flat, flat_base
    fast_spark.FUSED.update(rope=True, fp8=True, atomic_bwd=False, overlap_o_wgrad=False)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--skip-model", action="store_true")
    parser.add_argument("--skip-kernels", action="store_true")
    parser.add_argument("--truth", action="store_true", help="also score every variant against an all-FP32 run")
    args = parser.parse_args()
    if not args.skip_kernels:
        for rows in (8192, 4160):
            print(json.dumps({"kernels": rows, **check_kernels(rows)}), flush=True)
        print(json.dumps({"timing_ms": time_kernels()}), flush=True)
    if not args.skip_model:
        print(json.dumps({"model": check_model(args.checkpoint, args.text, args.batch, args.seed, args.truth)}),
              flush=True)


if __name__ == "__main__":
    main()
