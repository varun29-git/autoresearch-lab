"""Write the human-readable clean A/B report from analyzer output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=HERE / "AB_RESULTS.json")
    parser.add_argument("--out", type=Path, default=HERE / "REPORT.md")
    args = parser.parse_args()
    results = json.loads(args.results.read_text()) if args.results.exists() else {}
    lines = [
        "# AntiDoom clean A/B report",
        "",
        "> Natural completion is the primary endpoint. This report is generated from",
        "> full raw generations; no forced closure or repetition-assisted scores are",
        "> used in the clean comparison. Missing pairs are reported, never imputed.",
        "",
        "## Status",
        "",
        "The clean campaign is still in progress until every listed baseline has a",
        "validated final artifact. Legacy-assisted results are documented separately",
        "in `LEGACY_RESULTS.md`.",
        "",
        "## Paired results",
        "",
        "| Task / metric | Baseline | Repaired | Delta | McNemar p | Transition notes |",
        "|---|---:|---:|---:|---:|---|",
    ]
    any_complete = False
    for key, row in results.items():
        if row.get("status") == "missing":
            continue
        any_complete = True
        t = row["transitions"]
        note = f"+{t['gained_correct']} / -{t['lost_correct']}"
        lines.append(
            f"| {key} | {row['baseline_rate']:.4f} | {row['repaired_rate']:.4f} | "
            f"{row['repaired_rate'] - row['baseline_rate']:+.4f} | "
            f"{row['mcnemar']['p']:.4f} | {note} |"
        )
    if not any_complete:
        lines.append("| No complete paired results yet | — | — | — | — | — |")
    lines += [
        "",
        "## Interpretation rules",
        "",
        "- `gained_correct / lost_correct` counts are paired transitions, not aggregate",
        "  differences from unequal subsets.",
        "- Raw extraction and stop-gated correctness are shown separately by the analyzer.",
        "- A positive accuracy delta without natural-completion evidence is not called a",
        "  repair win.",
        "- No result is called proved solely because it is numerically positive; paired",
        "  uncertainty and generation-level transitions are required.",
        "",
        "## Checkpoint and legacy evidence",
        "",
        "See `CHECKPOINT_AUDIT.json` for the tensor audit and `LEGACY_RESULTS.md` for the",
        "assisted-run limitations and the historical frozen-gate evidence.",
        "",
    ]
    args.out.write_text("\n".join(lines))
    print(args.out)


if __name__ == "__main__":
    main()
