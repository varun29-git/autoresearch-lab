#!/usr/bin/env python3
"""Run a tensor-only ternary quantization and packing microbenchmark."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.ternary import (  # noqa: E402
    calibrate_activation_aware,
    pack_quantized,
    quantize_ternary,
    relative_frobenius_error,
    unpack_quantized,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="local .npy file containing one matrix")
    parser.add_argument("--rows", type=int, default=64, help="synthetic matrix rows")
    parser.add_argument("--columns", type=int, default=96, help="synthetic matrix columns")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mode", choices=("row", "block"), default="block")
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--activation-rows", type=int, default=16)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.input is None:
        if args.rows <= 0 or args.columns <= 0 or args.activation_rows <= 0:
            raise ValueError("synthetic dimensions must be positive")
        generator = np.random.default_rng(args.seed)
        weight = generator.standard_normal((args.rows, args.columns)).astype(np.float32)
        representative_x = generator.standard_normal(
            (args.activation_rows, args.columns)
        ).astype(np.float32)
        source = "synthetic_normal"
    else:
        weight = np.load(args.input, allow_pickle=False)
        if weight.ndim != 2:
            raise ValueError("the .npy input must contain one two-dimensional matrix")
        generator = np.random.default_rng(args.seed)
        representative_x = generator.standard_normal(
            (args.activation_rows, weight.shape[1])
        ).astype(np.float32)
        source = str(args.input)

    started = time.perf_counter()
    quantized = quantize_ternary(weight, args.mode, args.block_size)
    quantization_seconds = time.perf_counter() - started

    started = time.perf_counter()
    packed = pack_quantized(quantized)
    packing_seconds = time.perf_counter() - started

    started = time.perf_counter()
    unpacked = unpack_quantized(packed)
    restored = unpacked.dequantize()
    dequantization_seconds = time.perf_counter() - started

    report = {
        "scope": "tensor-level only; no full-model quality evaluation or QAT training",
        "source": source,
        "shape": list(weight.shape),
        "dtype": str(weight.dtype),
        "mode": args.mode,
        "block_size": args.block_size if args.mode == "block" else None,
        "weight_relative_frobenius_error": relative_frobenius_error(weight, restored),
        "code_roundtrip_exact": bool(np.array_equal(quantized.codes, unpacked.codes)),
        "code_histogram": {
            str(value): int(np.count_nonzero(quantized.codes == value))
            for value in (-1, 0, 1)
        },
        "packing": {
            "code": "0=-1, 1=0, 2=+1; code 3 rejected",
            "original_shape": list(packed.original_shape),
            "padded_shape": list(packed.padded_shape),
            "padding_values": packed.padding_values,
            "packed_code_bytes": int(packed.data.nbytes),
            "scale_bytes": int(packed.scales.nbytes),
            "raw_theoretical_2bit_bytes": (weight.size + 3) // 4,
        },
        "timing_seconds": {
            "quantize": quantization_seconds,
            "pack": packing_seconds,
            "unpack_and_dequantize": dequantization_seconds,
        },
    }
    if not args.no_calibrate:
        calibration = calibrate_activation_aware(
            weight,
            representative_x,
            mode=args.mode,
            block_size=args.block_size,
        )
        report["activation_aware_calibration"] = calibration.to_dict()
        report["activation_aware_calibration"]["definition"] = (
            "logits=x@W.T; activations=SiLU(logits); first minimum on 0.5..1.5 grid"
        )

    text = json.dumps(report, indent=2, allow_nan=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
