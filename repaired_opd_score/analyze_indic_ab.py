"""Aggregate paired Indic task/shard results without dropping language cells."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LANGS = ["hi", "bn", "ta", "te", "mr", "gu", "kn"]
TASKS = ["milu", "arc_indic", "belebele_indic"]


def read_final(root: Path, tag: str) -> dict[str, Any]:
    path = root / tag / "results" / tag / "final.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def collect(root: Path, task: str, model: str) -> dict[str, Any]:
    cells = {}
    for suffix in ("a", "b"):
        data = read_final(root, f"ab-{task}-{model}-{suffix}")
        cells.update(data["summary"]["cells"])
    missing = [lang for lang in LANGS if lang not in cells]
    if missing:
        raise RuntimeError(f"missing {model}/{task} cells: {missing}")
    return cells


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent / "fetched_clean")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "INDIC_AB_RESULTS.json")
    args = parser.parse_args()
    report = {}
    for task in TASKS:
        try:
            base = collect(args.root, task, "baseline")
            repair = collect(args.root, task, "release")
        except (FileNotFoundError, RuntimeError) as error:
            report[task] = {"status": "missing", "error": str(error)}
            continue
        report[task] = {
            "status": "complete",
            "baseline": base,
            "repaired": repair,
            "delta_by_language": {
                lang: {
                    "raw": round(repair[lang]["raw_correct"] - base[lang]["raw_correct"], 4),
                    "stop_gated": round(repair[lang]["stop_gated_correct"] - base[lang]["stop_gated_correct"], 4),
                    "finished": round(repair[lang]["finished"] - base[lang]["finished"], 4),
                } for lang in LANGS
            },
            "macro_mean": {
                model: {
                    "raw": round(sum(cells[lang]["raw_correct"] for lang in LANGS) / 7, 4),
                    "stop_gated": round(sum(cells[lang]["stop_gated_correct"] for lang in LANGS) / 7, 4),
                    "finished": round(sum(cells[lang]["finished"] for lang in LANGS) / 7, 4),
                } for model, cells in (("baseline", base), ("repaired", repair))
            },
        }
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
