#!/usr/bin/env python3
"""Report exact TQ tensor-payload sizes and default mixed-precision exceptions."""

import argparse
import json
from pathlib import Path
import sys

ALTERNATE_DIRECTION = Path(__file__).resolve().parents[1]
if str(ALTERNATE_DIRECTION) not in sys.path:
    sys.path.insert(0, str(ALTERNATE_DIRECTION))

from compact.gguf import build_gguf_budget
from compact.memory import ARCHITECTURES
from compact.provenance import source_provenance

TOKENIZER_BYTES = {"A": 7_031_645, "B": 10_115_786, "C": 9_894_271}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ALTERNATE_DIRECTION / "results" / "gguf_package_budget.json")
    args = parser.parse_args()
    report = build_gguf_budget(ARCHITECTURES, TOKENIZER_BYTES)
    report.update(source_provenance([
        "Alternate direction/compact/gguf.py",
        "Alternate direction/compact/memory.py",
        "Alternate direction/compact/provenance.py",
        "Alternate direction/scripts/gguf_package_budget.py",
    ]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for row in report["scenarios"]:
        if row["vocab_size"] == 65536 and row["pure"]:
            print(row["architecture"], row["quantization"],
                  f"{row['estimated_package_MB_decimal']:.2f} MB",
                  f"{row['estimated_package_MiB']:.2f} MiB")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
