"""Before 32K SFT: is training attention correct and affordable at long lengths?

``kernel``: the trainer's AITER varlen call (same arguments as ``train.install_attention``)
against an FP32 SDPA reference on 512-query blocks at the start, middle and end of 4K,
8K, 16K and 32K documents, forward and backward, full and 512-window attention. The
reference builds only a block's [512 x keys] scores, so it fits at 32K; dK and dV are
compared over the whole document, accumulated from the same blocks. Timing compares
one layer's attention at 16 x 4096 against 2 x 32768 tokens.

``step``: the real model and recipe from ``train.build_model`` doing forward and
backward on 65,536-token micro-batches laid out as pretraining (16 x 4096 packed),
32K rows of short conversations, one 32K conversation per row, and a realistic mix;
reports time, tokens per second, peak memory and that loss and gradients are finite.

GPU only. Run when no training job is on the device.
"""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from spark_cpt.attn_probe import elapsed_ms, make_inputs, packed_lengths, relative

HEADS, KV_HEADS, HEAD_DIM, BLOCK = 8, 2, 256, 512


def varlen(q, k, v, cu, longest, window):
    from aiter.ops.mha import flash_attn_varlen_func
    flash_window = (-1, -1) if window is None else (window - 1, 0)
    out = flash_attn_varlen_func(q, k, v, cu, cu, longest, longest, causal=True, window_size=flash_window,
                                 return_lse=torch.is_grad_enabled())
    return out[0] if isinstance(out, tuple) else out


def block_reference(q, k, v, start, window):
    """FP32 attention of queries [start, start + len(q)) over keys [k_start, start + len(q))."""
    end = start + q.shape[0]
    k_start = start - k.shape[0] + q.shape[0]
    repeat = q.shape[1] // k.shape[1]
    row = torch.arange(start, end, device=q.device)[:, None]
    col = torch.arange(k_start, end, device=q.device)[None, :]
    allowed = col <= row
    if window is not None:
        allowed &= row - col < window
    out = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1).repeat_interleave(repeat, 0),
                                         v.transpose(0, 1).repeat_interleave(repeat, 0), attn_mask=allowed)
    return out.transpose(0, 1)


def kernel_check(lengths, window, seed=11, device="cuda", attend=varlen, head_dim=HEAD_DIM):
    generator = torch.Generator(device=device).manual_seed(seed)

    def make(*shape):
        return (torch.randn(shape, generator=generator, device=device) * 0.5).to(torch.bfloat16)
    total = sum(lengths)
    q, k, v = make(total, HEADS, head_dim), make(total, KV_HEADS, head_dim), make(total, KV_HEADS, head_dim)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device=device, dtype=torch.int32)
    q, k, v = (x.requires_grad_(True) for x in (q, k, v))
    out = attend(q, k, v, cu, max(lengths), window)
    grad = torch.zeros_like(out); blocks = []
    for doc, length in enumerate(lengths):
        base, stop = int(cu[doc]), 0
        for start in sorted({0, max(0, length // 2 - BLOCK // 2), max(0, length - BLOCK)}):
            if start < stop:
                continue
            stop = min(length, start + BLOCK)
            grad[base + start:base + stop] = make(stop - start, HEADS, head_dim)
            blocks.append((doc, start, stop))
    out.backward(grad)
    worst, dk_ref, dv_ref = {}, {}, {}
    for doc, start, stop in blocks:
        base, length = int(cu[doc]), lengths[doc]
        k_start = 0 if window is None else max(0, start - window + 1)
        qb = q.detach()[base + start:base + stop].float().requires_grad_(True)
        kb = k.detach()[base + k_start:base + stop].float().requires_grad_(True)
        vb = v.detach()[base + k_start:base + stop].float().requires_grad_(True)
        ref = block_reference(qb, kb, vb, start, window)
        ref.backward(grad[base + start:base + stop].float())
        for key, got, want in (("out", out.detach()[base + start:base + stop], ref.detach()),
                               ("dq", q.grad[base + start:base + stop], qb.grad)):
            worst[key] = max(worst.get(key, 0.0), relative(got, want))
        for store, partial in ((dk_ref, kb.grad), (dv_ref, vb.grad)):
            total = store.setdefault(doc, torch.zeros((length, KV_HEADS, head_dim), device=device))
            total[k_start:stop] += partial
    for doc, length in enumerate(lengths):
        span = slice(int(cu[doc]), int(cu[doc + 1]))
        worst["dk"] = max(worst.get("dk", 0.0), relative(k.grad[span], dk_ref[doc]))
        worst["dv"] = max(worst.get("dv", 0.0), relative(v.grad[span], dv_ref[doc]))
    finite = all(bool(torch.isfinite(x.grad).all()) for x in (q, k, v))
    return {key: round(value, 5) for key, value in worst.items()} | {"finite_grads": finite}


def kernel_timing(window, warmup, reps):
    layouts = {"16x4096_packed": packed_lengths(16, 4096, 3), "2x32768_packed": packed_lengths(2, 32768, 3),
               "2x32768_one_doc": [32768, 32768]}
    timing = {}
    for name, lengths in layouts.items():
        q, k, v, grad, cu = make_inputs(lengths, HEADS, KV_HEADS, HEAD_DIM, 1)
        qg, kg, vg = (x.clone().requires_grad_(True) for x in (q, k, v))

        def step():
            varlen(qg, kg, vg, cu, max(lengths), window).backward(grad)
        timing[name + "_fwd_bwd_ms"] = elapsed_ms(step, warmup, reps)
    return timing


def row_layouts():
    def short(rows, length, seed):
        """Rows of ``length`` filled with log-normal conversations (mean ~1k tokens)."""
        lengths, out = packed_lengths(rows, length, seed), []
        for _ in range(rows):
            row, used = [], 0
            while used < length:
                row.append(lengths.pop(0)); used += row[-1]
            out.append(row)
        return out
    mixed_tail = short(1, 32768 - 24576, 5)[0]
    return {"pretrain_16x4096": short(16, 4096, 3), "sft_2x32768_short": short(2, 32768, 3),
            "sft_2x32768_one_doc": [[32768], [32768]], "sft_2x32768_mix": [[24576] + mixed_tail, short(1, 32768, 7)[0]]}


def batch_for(rows, seed):
    from terminus.document_attention import DocumentLayout
    length = sum(rows[0])
    generator = torch.Generator().manual_seed(seed)
    inputs = torch.randint(3, 65536, (len(rows), length), generator=generator)
    targets = torch.full_like(inputs, -100)
    positions = torch.zeros_like(inputs); segments = torch.full_like(inputs, -1)
    for r, row in enumerate(rows):
        if sum(row) != length:
            raise ValueError("every row must fill the same length")
        cursor = 0
        for number, size in enumerate(row):
            inputs[r, cursor] = 0
            targets[r, cursor:cursor + size - 1] = inputs[r, cursor + 1:cursor + size]
            positions[r, cursor:cursor + size] = torch.arange(size); segments[r, cursor:cursor + size] = number
            cursor += size
    return inputs, targets, DocumentLayout.from_cpu(positions, segments)


def step_probe(init, precision, warmup, reps):
    from spark_cpt.train import build_model
    model, recipe = build_model(SimpleNamespace(precision=precision, init=init, portable=False), 32768)
    results = []
    for name, rows in row_layouts().items():
        x, y, layout = batch_for(rows, seed=1)
        x, y, layout = x.cuda(), y.cuda(), layout.to("cuda")
        losses = []

        def step():
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(x, y, return_logits=False, document_layout=layout)
            loss = result["loss_sum"] / result["loss_tokens"]
            loss.backward(); losses.append(float(loss))
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            best, mean = elapsed_ms(step, warmup, reps)
        except torch.OutOfMemoryError as error:
            results.append({"layout": name, "error": f"OOM: {error}"[:300]}); print(json.dumps(results[-1]), flush=True)
            continue
        squares = sum(float(p.grad.float().pow(2).sum()) for p in model.parameters() if p.grad is not None)
        row = {"layout": name, "rows": len(rows), "row_length": sum(rows[0]), "segments": sum(map(len, rows)),
               "longest_segment": max(max(r) for r in rows), "fwd_bwd_ms": [best, mean],
               "tokens_per_s": round(x.numel() / (best / 1000)), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
               "loss_finite": all(map(lambda v: v == v and abs(v) != float("inf"), losses)),
               "grad_norm": round(squares ** 0.5, 4), "precision": precision}
        results.append(row); print(json.dumps(row), flush=True)
    base = next((r for r in results if r["layout"] == "pretrain_16x4096" and "fwd_bwd_ms" in r), None)
    if base:
        print(json.dumps({"slowdown_vs_pretrain": {r["layout"]: round(r["fwd_bwd_ms"][0] / base["fwd_bwd_ms"][0], 3)
                                                   for r in results if "fwd_bwd_ms" in r}}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("part", choices=("kernel", "step", "all"))
    parser.add_argument("--init", help="Spark checkpoint directory for the step probe")
    parser.add_argument("--precision", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument("--lengths", default="4096,8192,16384,32768")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    if args.part in ("kernel", "all"):
        lengths = [int(n) for n in args.lengths.split(",")]
        for window in (None, 512):
            row = {"part": "kernel", "window": window, "lengths": lengths,
                   "max_rel_error": kernel_check(lengths, window)} | kernel_timing(window, args.warmup, args.reps)
            print(json.dumps(row), flush=True)
    if args.part in ("step", "all"):
        if not args.init:
            parser.error("the step probe needs --init")
        step_probe(args.init, args.precision, args.warmup, args.reps)


if __name__ == "__main__":
    main()
