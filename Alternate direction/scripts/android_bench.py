#!/usr/bin/env python3
"""Benchmark an existing GGUF on one attached Android device using adb."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.android import (  # noqa: E402
    DEFAULT_CONTEXTS,
    AdbClient,
    AdbError,
    AndroidBenchmark,
)


def positive_integer(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="existing local GGUF; never downloaded")
    parser.add_argument("--llama-bench", type=Path, required=True, help="local arm64-v8a llama-bench binary")
    parser.add_argument("--llama-cli", type=Path, required=True, help="local arm64-v8a llama-cli binary")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for raw logs and manifest")
    parser.add_argument("--adb", default="adb", help="adb executable path")
    parser.add_argument("--serial", help="adb device serial; recommended when multiple devices are attached")
    parser.add_argument(
        "--remote-root", default="/data/local/tmp/compact-intelligence",
        help="device directory under which a unique run directory is created",
    )
    parser.add_argument(
        "--contexts", type=positive_integer, nargs="+", default=list(DEFAULT_CONTEXTS),
        help="separate llama-cli KV/context probe sizes (default: 512 4096 8192)",
    )
    parser.add_argument("--prefill", type=positive_integer, default=512, help="llama-bench prompt tokens")
    parser.add_argument("--decode", type=positive_integer, default=128, help="llama-bench generated tokens")
    parser.add_argument("--repetitions", type=positive_integer, default=3)
    parser.add_argument("--threads", type=positive_integer)
    parser.add_argument("--poll-interval", type=float, default=0.2, help="RSS/thermal poll interval in seconds")
    parser.add_argument("--timeout-seconds", type=positive_integer, default=3600, help="timeout per remote run")
    parser.add_argument("--remote-lib-dir", help="optional device directory for shared native libraries")
    parser.add_argument(
        "--one-token", action="store_true",
        help="generate one token in each llama-cli context run and retain parseable internal timings",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.poll_interval <= 0:
        raise ValueError("--poll-interval must be positive")
    benchmark = AndroidBenchmark(
        AdbClient(args.adb, args.serial),
        model=args.model,
        llama_bench=args.llama_bench,
        llama_cli=args.llama_cli,
        output_dir=args.output_dir,
        remote_root=args.remote_root,
        contexts=tuple(args.contexts),
        prefill=args.prefill,
        decode=args.decode,
        repetitions=args.repetitions,
        threads=args.threads,
        poll_interval=args.poll_interval,
        timeout_seconds=args.timeout_seconds,
        library_path=args.remote_lib_dir,
        one_token=args.one_token,
    )
    try:
        manifest = benchmark.run()
    except (AdbError, FileNotFoundError, ValueError) as error:
        print(f"android benchmark failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps({
        "status": manifest["status"],
        "manifest": str(args.output_dir / "manifest.json"),
        "ttft": manifest["ttft"]["status"],
        "energy": manifest["energy"]["status"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
