"""Time AITER CK attention backward, deterministic vs atomic, at Spark shapes, and hunt NaNs.

Spark-X2.6 attention: 8 query heads, 2 KV heads, head_dim 256, BF16, 21 sliding layers
(window 512 including the query) and 7 global layers. Forward and backward are timed
separately on 16 x 4096 rows of packed documents. The NaN hunt runs many random packings,
including very short documents, and compares atomic gradients with deterministic ones.
"""
from __future__ import annotations

import argparse
import json
import statistics

import torch
from aiter.ops.mha import flash_attn_varlen_func

HEADS, KV_HEADS, HEAD_DIM = 8, 2, 256


def packed(rows, seqlen, generator, mu, sigma, low):
    lengths = []
    for _ in range(rows):
        left = seqlen
        while left:
            length = int(torch.empty(1).log_normal_(mu, sigma, generator=generator).clamp(low, seqlen).item())
            lengths.append(min(length, left))
            left -= lengths[-1]
    return lengths


def inputs(lengths, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    total = sum(lengths)

    def make(heads):
        return (torch.randn((total, heads, HEAD_DIM), generator=generator, device="cuda") * 0.5).to(torch.bfloat16)

    q, k, v, grad = make(HEADS), make(KV_HEADS), make(KV_HEADS), make(HEADS)
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    return q, k, v, grad, cu


def attend(q, k, v, cu, max_len, window, deterministic):
    flash_window = (-1, -1) if window is None else (window - 1, 0)
    out = flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len, causal=True, window_size=flash_window,
                                 deterministic=deterministic, how_v3_bf16_cvt=0,
                                 return_lse=torch.is_grad_enabled())
    return out[0] if isinstance(out, tuple) else out


def timed(function, warmup, reps):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return round(statistics.median(samples), 3)


def time_layout(name, lengths, window, deterministic, warmup, reps):
    q, k, v, grad, cu = inputs(lengths, 1)
    max_len = max(lengths)
    with torch.no_grad():
        forward = timed(lambda: attend(q, k, v, cu, max_len, window, deterministic), warmup, reps)
    qg, kg, vg = (x.clone().requires_grad_(True) for x in (q, k, v))
    out = attend(qg, kg, vg, cu, max_len, window, deterministic)
    backward = timed(lambda: torch.autograd.grad(out, (qg, kg, vg), grad, retain_graph=True), warmup, reps)
    return {"layout": name, "window": window, "deterministic": deterministic, "docs": len(lengths),
            "fwd_ms": forward, "bwd_ms": backward}


def nan_hunt(trials, window, rows, seqlen):
    generator = torch.Generator().manual_seed(11)
    found = []
    worst = 0.0
    for trial in range(trials):
        mu, sigma, low = [(6.5, 1.0, 16), (4.0, 1.5, 1), (2.5, 1.0, 1), (7.5, 0.7, 64)][trial % 4]
        lengths = packed(rows, seqlen, generator, mu, sigma, low)
        q, k, v, grad, cu = inputs(lengths, 100 + trial)
        max_len = max(lengths)
        grads = {}
        for deterministic in (True, False):
            qg, kg, vg = (x.clone().requires_grad_(True) for x in (q, k, v))
            out = attend(qg, kg, vg, cu, max_len, window, deterministic)
            grads[deterministic] = torch.autograd.grad(out, (qg, kg, vg), grad)
        bad = [name for name, g in zip("qkv", grads[False]) if not torch.isfinite(g).all()]
        bad_det = [name for name, g in zip("qkv", grads[True]) if not torch.isfinite(g).all()]
        if bad or bad_det:
            short = sorted(lengths)[:8]
            found.append({"trial": trial, "atomic_nonfinite": bad, "deterministic_nonfinite": bad_det,
                          "docs": len(lengths), "shortest": short, "max_len": max_len})
        else:
            for a, d in zip(grads[False], grads[True]):
                worst = max(worst, ((a.float() - d.float()).abs().max() / d.float().abs().max().clamp_min(1e-6)).item())
    return {"window": window, "trials": trials, "nonfinite_trials": len(found), "examples": found[:6],
            "max_rel_atomic_vs_det": round(worst, 6)}


def stress_lengths(trial, rows, seqlen, generator):
    """Adversarial packings: tiny documents, window boundaries, singletons beside full rows."""
    family = trial % 5
    lengths = []
    for _ in range(rows):
        left = seqlen
        while left:
            if family == 0:
                length = int(torch.randint(1, 9, (1,), generator=generator))
            elif family == 1:
                length = int((511, 512, 513, 1, 2)[int(torch.randint(0, 5, (1,), generator=generator))])
            elif family == 2:
                length = 1 if torch.rand(1, generator=generator).item() < 0.5 else seqlen
            elif family == 3:
                length = int(torch.randint(1, 600, (1,), generator=generator))
            else:
                length = int(torch.empty(1).log_normal_(5.0, 2.0, generator=generator).clamp(1, seqlen).item())
            lengths.append(min(length, left))
            left -= lengths[-1]
    return lengths


def stress(trials, window, rows, seqlen):
    generator = torch.Generator().manual_seed(23 + (window or 0))
    nonfinite, worst_det, worst_repeat = [], 0.0, 0.0
    for trial in range(trials):
        lengths = stress_lengths(trial, rows, seqlen, generator)
        q, k, v, grad, cu = inputs(lengths, 1000 + trial)
        scale = 1.0 + 3.0 * (trial % 3)  # sharper softmax on some trials
        q = (q.float() * scale).to(torch.bfloat16)
        max_len = max(lengths)
        runs = []
        for deterministic in (True, False, False):
            qg, kg, vg = (x.clone().requires_grad_(True) for x in (q, k, v))
            out = attend(qg, kg, vg, cu, max_len, window, deterministic)
            runs.append(torch.autograd.grad(out, (qg, kg, vg), grad))
        bad = [i for i, run in enumerate(runs) if not all(torch.isfinite(g).all() for g in run)]
        if bad:
            nonfinite.append({"trial": trial, "family": trial % 5, "runs": bad, "docs": len(lengths),
                              "shortest": sorted(lengths)[:6]})
            continue
        for a, d, r in zip(runs[1], runs[0], runs[2]):
            denom = d.float().abs().max().clamp_min(1e-6)
            worst_det = max(worst_det, ((a.float() - d.float()).abs().max() / denom).item())
            worst_repeat = max(worst_repeat, ((a.float() - r.float()).abs().max() / denom).item())
    return {"stress_window": window, "trials": trials, "nonfinite_trials": len(nonfinite), "examples": nonfinite[:6],
            "max_rel_atomic_vs_det": round(worst_det, 6), "max_rel_atomic_repeat": round(worst_repeat, 6)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=16)
    parser.add_argument("--seqlen", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--stress", type=int, default=0, help="only run this many adversarial trials per window")
    args = parser.parse_args()
    if args.stress:
        for window in (512, None):
            print(json.dumps(stress(args.stress, window, 4, args.seqlen)), flush=True)
        return
    generator = torch.Generator().manual_seed(3)
    layouts = {"full_docs": [args.seqlen] * args.rows,
               "packed_1k": packed(args.rows, args.seqlen, generator, 6.5, 1.0, 16),
               "packed_short": packed(args.rows, args.seqlen, generator, 4.0, 1.5, 1)}
    for window in (512, None):
        for name, lengths in layouts.items():
            for deterministic in (True, False):
                print(json.dumps(time_layout(name, lengths, window, deterministic, args.warmup, args.reps)), flush=True)
    for window in (512, None):
        print(json.dumps(nan_hunt(args.trials, window, 4, args.seqlen)), flush=True)


if __name__ == "__main__":
    main()
