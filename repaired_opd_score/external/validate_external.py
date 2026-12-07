"""Validate that every external benchmark row is traceable to its source card.

This is a guard against fabricated or misattributed numbers.  It reads
``EXTERNAL_BENCHMARKS.json`` and checks that each row's score appears in the
card named by ``source_card`` (either as the raw value or as a fraction).

Run from the repository root:

    python repaired_opd_score/external/validate_external.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARDS = HERE / "model_cards"


def numbers_in(text: str) -> list[float]:
    values = []
    for token in re.findall(r"-?\d+(?:\.\d+)?", text):
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def matches(score: float, values: list[float]) -> bool:
    candidates = {score, score / 100.0, score * 100.0}
    for value in values:
        for candidate in candidates:
            if abs(value - candidate) <= 1e-6:
                return True
    return False


def main() -> int:
    manifest = json.loads((HERE / "EXTERNAL_BENCHMARKS.json").read_text())
    failures = []
    checked = 0
    for row in manifest["rows"]:
        card = CARDS / row["source_card"]
        if not card.exists():
            failures.append((row, f"missing card {card.name}"))
            continue
        values = numbers_in(card.read_text(errors="replace"))
        checked += 1
        if not matches(float(row["score"]), values):
            failures.append((row, "score not found in source card"))

    print(f"checked {checked} rows against {len(list(CARDS.glob('*.md')))} cards")
    if failures:
        print(f"FAIL: {len(failures)} rows are not traceable")
        for row, reason in failures:
            print(
                f"  {row['model']} {row['benchmark']}={row['score']} "
                f"source={row['source_card']}: {reason}"
            )
        return 1
    print("OK: every row is traceable to its source card")
    return 0


if __name__ == "__main__":
    sys.exit(main())
