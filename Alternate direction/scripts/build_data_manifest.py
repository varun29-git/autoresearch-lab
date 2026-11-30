#!/usr/bin/env python3
"""Build a deterministic dataset manifest on CPU from local JSONL files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from compact.data_manifest import ManifestError, write_data_manifest  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect JSONL text without repairing it and write a self-checksummed JSON manifest. "
            "Whitespace token proxies are not model tokens."
        )
    )
    parser.add_argument("inputs", nargs="+", help="source JSONL files, opened read-only")
    parser.add_argument("--output", required=True, help="manifest JSON output path")
    parser.add_argument(
        "--holdout",
        action="append",
        default=[],
        help="holdout JSONL for exact-text contamination hashes; repeatable",
    )
    parser.add_argument(
        "--configuration",
        help="optional UTF-8 JSON configuration override (quality filtering rules)",
    )
    parser.add_argument(
        "--translation-output",
        action="store_true",
        help="explicitly designate translation inputs for downstream-use only",
    )
    parser.add_argument(
        "--translation-manifest",
        help="source manifest supplied with translation outputs; required with --translation-output",
    )
    parser.add_argument(
        "--translation-manifest-sha256",
        help="SHA-256 of the exact supplied source manifest file bytes",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configuration = None
    if args.configuration:
        try:
            configuration = json.loads(
                Path(args.configuration).read_bytes().decode("utf-8", errors="strict")
            )
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            parser.error(f"cannot read configuration: {type(exc).__name__}")
    try:
        manifest = write_data_manifest(
            args.output,
            args.inputs,
            holdout_paths=args.holdout,
            configuration=configuration,
            translation_output=args.translation_output,
            translation_manifest_path=args.translation_manifest,
            translation_manifest_sha256=args.translation_manifest_sha256,
        )
    except ManifestError as exc:
        parser.error(str(exc))
    sys.stdout.write(
        json.dumps(
            {"output": args.output, "manifest_sha256": manifest["manifest_sha256"]},
            sort_keys=True,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
