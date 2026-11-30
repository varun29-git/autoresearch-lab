#!/usr/bin/env python
"""Correctness and CUDA-event timing sweep for production FP8 wgrad shapes.

Run with the cluster venv on an MI300X, from the repository root:

    PYTHONPATH=$PWD python production/amd/wgrad_v2_probe.py

The default is two warmups and a median of five timed calls. Every candidate
uses operands from quantize_directions(eps=0.0, rowwise=False,
transposed=True), and must have RMS relative error below 1e-4 against TE.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch


SHAPES = (
    ("qkv", 3840, 2304, 65536),
    ("o", 2304, 2304, 65536),
    ("gate_up", 11520, 2304, 65536),
    ("down", 2304, 5760, 65536),
)
ERROR_LIMIT = 1e-4


def _launch(splits, bm, bn, warps, stages, programs=0):
    return {"splits": splits, "bm": bm, "bn": bn, "num_warps": warps,
            "num_stages": stages, "waves_per_eu": 0, "programs": programs}


def _name(family, spec):
    value = (f"{family}_s{spec['splits']:02d}_bm{spec['bm']}_bn{spec['bn']}"
             f"_w{spec['num_warps']}_st{spec['num_stages']}")
    return value if not spec["programs"] else f"{value}_pp{spec['programs']}"


def configurations(n):
    """Yield split-K, wide-N, deep-pipeline, and persistent-CTA candidates."""
    for splits in (4, 8, 16, 32):
        spec = _launch(splits, 128, 128, 8, 2)
        yield _name("fused", spec), spec

    if n == 2304:
        for splits in (8, 16, 32):
            spec = _launch(splits, 64, 256, 8, 1)
            yield _name("wide", spec), spec
        for splits in (8, 16):
            spec = _launch(splits, 128, 256, 8, 1)
            yield _name("wide", spec), spec

    for splits in (16, 32):
        for stages in (3, 4):
            spec = _launch(splits, 64, 64, 4, stages)
            yield _name("deep", spec), spec
        spec = _launch(splits, 32, 128, 4, 3)
        yield _name("deep", spec), spec
        for stages in (4, 5):
            spec = _launch(splits, 32, 64, 4, stages)
            yield _name("deep", spec), spec

    for splits in (8, 16, 32):
        for programs in (304, 608):
            spec = _launch(splits, 128, 128, 8, 2, programs)
            yield _name("persistent", spec), spec


def _rms_relative(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return float("inf")
    if not bool(torch.isfinite(actual).all().item()):
        return float("inf")
    difference = actual - reference
    numerator = difference.square().mean().sqrt()
    denominator = reference.square().mean().sqrt().clamp_min(1e-30)
    return float((numerator / denominator).item())


def _time_median(fn, iterations, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _emit(record):
    print(json.dumps(record, allow_nan=False), flush=True)


def _run_variant(shape, fn, variant, metadata, reference, iterations, warmup):
    record = {"shape": shape, "variant": variant, "ms": None, "err": None, **metadata}
    try:
        actual = fn()
        error = _rms_relative(actual, reference)
        record["err"] = error if math.isfinite(error) else None
        del actual
        if not math.isfinite(error) or error >= ERROR_LIMIT:
            record["error"] = f"RMS relative error must be < {ERROR_LIMIT}"
        else:
            record["ms"] = _time_median(fn, iterations, warmup)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
    _emit(record)
    return record


def _candidate(gt, xt, m, n, k, spec):
    workspace = []

    def call():
        from production.amd import wgrad_v2

        if not workspace:
            workspace.append(wgrad_v2.WgradWorkspace(
                m, n, k, splits=spec["splits"], bm=spec["bm"], bn=spec["bn"],
                device=gt[0].device))
        return wgrad_v2.gemm(
            gt, xt, rhs_group_size=1, out_dtype=torch.float32,
            workspace=workspace[0], **spec)

    return call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", default=",".join(row[0] for row in SHAPES),
                        help="comma-separated subset of qkv,o,gate_up,down")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    if args.iters < 1 or args.warmup < 0:
        parser.error("--iters must be positive and --warmup must be nonnegative")
    selected = [name.strip() for name in args.shapes.split(",") if name.strip()]
    unknown = [name for name in selected if name not in {row[0] for row in SHAPES}]
    if unknown:
        parser.error(f"unknown shapes: {unknown}")
    if not torch.cuda.is_available():
        _emit({"error": "a ROCm CUDA device is required; run this probe on the MI300X pod"})
        return 2

    from production.amd import fp8_kernels, te_gemm

    _emit({"device": torch.cuda.get_device_name(0), "hip": str(torch.version.hip),
           "torch": torch.__version__, "warmup": args.warmup, "iters": args.iters})
    winners = {}
    failures = 0
    for shape_index, (name, m, n, k) in enumerate(SHAPES):
        if name not in selected:
            continue
        torch.manual_seed(20261118 + shape_index)
        gradient = torch.randn((k, m), device="cuda", dtype=torch.bfloat16)
        values = torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
        gt = fp8_kernels.quantize_directions(
            gradient, rowwise=False, transposed=True, eps=0.0)[1]
        xt = fp8_kernels.quantize_directions(
            values, rowwise=False, transposed=True, eps=0.0)[1]
        reference = te_gemm.gemm(
            gt, xt, rhs_group_size=1, out_dtype=torch.float32)
        torch.cuda.synchronize()

        def baseline():
            return fp8_kernels.gemm(
                gt, xt, rhs_group_size=1, out_dtype=torch.float32, splits=4)

        records = [_run_variant(name, baseline, "production_s4", {"splits": 4},
                                reference, args.iters, args.warmup)]
        for variant, spec in configurations(n):
            call = _candidate(gt, xt, m, n, k, spec)
            records.append(_run_variant(name, call, variant, spec, reference,
                                        args.iters, args.warmup))
            del call
            torch.cuda.empty_cache()

        failures += sum(record["ms"] is None for record in records)
        valid = [record for record in records if record["ms"] is not None]
        if valid:
            winners[name] = min(valid, key=lambda record: record["ms"])
        del gradient, values, gt, xt, reference, baseline
        torch.cuda.empty_cache()

    for name, _, _, _ in SHAPES:
        if name not in selected:
            continue
        best = winners.get(name)
        _emit({"shape": name, "best_variant": best["variant"] if best else None,
               "ms": best["ms"] if best else None, "err": best["err"] if best else None})
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
