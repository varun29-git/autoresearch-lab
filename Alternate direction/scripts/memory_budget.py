#!/usr/bin/env python3
"""Emit native 2-bit package, KV-cache, and configurable RAM estimates."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.memory import MIB, build_memory_budget  # noqa: E402


def parse_args():
    default_output = Path(__file__).resolve().parents[1] / "results" / "memory_budget.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--scale-dtype", choices=("float16", "bfloat16", "float32"), default="float32")
    parser.add_argument("--high-precision-dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--tokenizer-bytes-a", type=int, default=0)
    parser.add_argument("--tokenizer-bytes-b", type=int, default=0)
    parser.add_argument("--tokenizer-bytes-c", type=int, default=0)
    parser.add_argument("--tensor-header-bytes", type=int, default=0)
    parser.add_argument("--container-header-bytes", type=int, default=0)
    parser.add_argument("--resident-overhead-mib", type=float, default=0.0)
    parser.add_argument("--peak-workspace-mib", type=float, default=0.0)
    parser.add_argument("--realistic-context", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.resident_overhead_mib < 0 or args.peak_workspace_mib < 0:
        raise ValueError("memory overhead estimates cannot be negative")
    report = build_memory_budget(
        block_size=args.block_size,
        scale_dtype=args.scale_dtype,
        high_precision_dtype=args.high_precision_dtype,
        tokenizer_bytes={
            "A": args.tokenizer_bytes_a,
            "B": args.tokenizer_bytes_b,
            "C": args.tokenizer_bytes_c,
        },
        tensor_header_bytes=args.tensor_header_bytes,
        container_header_bytes=args.container_header_bytes,
        resident_runtime_overhead_bytes=round(args.resident_overhead_mib * MIB),
        peak_workspace_bytes=round(args.peak_workspace_mib * MIB),
        realistic_context=args.realistic_context,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["summary"])
    print("JSON written to {}".format(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
