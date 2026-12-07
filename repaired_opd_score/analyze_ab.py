"""Offline paired A/B analyzer for the clean campaign.

Reads clean `final.json` artifacts from local disk and emits transition
matrices, McNemar tests and rate intervals.  No GPU and no network access.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def load_final(root: Path, tag: str) -> dict[str, Any]:
    path = root / tag / "results" / tag / "final.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def key(item: dict[str, Any]) -> tuple[int, int]:
    return int(item["row_id"]), int(item["sample_id"])


def primary(item: dict[str, Any], metric: str) -> bool:
    scope = "stop_gated" if metric == "stop_gated" else "raw"
    values = item[scope]
    if "correct" in values:
        return bool(values["correct"])
    if "strict" in values:
        return bool(values["strict"])
    return bool(list(values.values())[0]) if values else False


def mcnemar(base: dict[tuple[int, int], bool], repair: dict[tuple[int, int], bool]) -> dict[str, float]:
    b01 = sum(1 for k in base if not base[k] and repair.get(k, False))
    b10 = sum(1 for k in base if base[k] and not repair.get(k, False))
    n = b01 + b10
    z = (b01 - b10) / math.sqrt(n) if n else 0.0
    p = math.erfc(abs(z) / math.sqrt(2))
    return {"gained": b01, "lost": b10, "z": round(z, 4), "p": round(p, 6)}


def rate_delta(base: dict[tuple[int, int], dict[str, Any]],
               repair: dict[tuple[int, int], dict[str, Any]],
               field: str, *, samples: int = 2000, seed: int = 0) -> dict[str, float]:
    keys = sorted(set(base) & set(repair))
    if not keys:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0}
    rng = random.Random(seed)
    observed = sum(float(repair[k][field]) - float(base[k][field]) for k in keys) / len(keys)
    boot = []
    for _ in range(samples):
        picked = [keys[rng.randrange(len(keys))] for _ in keys]
        boot.append(sum(float(repair[k][field]) - float(base[k][field]) for k in picked) / len(keys))
    boot.sort()
    return {
        "delta": round(observed, 4),
        "lo": round(boot[int(0.025 * (len(boot) - 1))], 4),
        "hi": round(boot[int(0.975 * (len(boot) - 1))], 4),
    }


def transitions(base: dict[tuple[int, int], bool], repair: dict[tuple[int, int], bool]) -> dict[str, int]:
    out = {
        "unchanged_incorrect": 0,
        "unchanged_correct": 0,
        "gained_correct": 0,
        "lost_correct": 0,
    }
    for k, before in base.items():
        after = repair.get(k, False)
        if before and after:
            out["unchanged_correct"] += 1
        elif before and not after:
            out["lost_correct"] += 1
        elif not before and after:
            out["gained_correct"] += 1
        else:
            out["unchanged_incorrect"] += 1
    return out


def pair_task(root: Path, task: str, metric: str = "stop_gated") -> dict[str, Any]:
    base_final = load_final(root, f"ab-{task}-baseline")
    repair_final = load_final(root, f"ab-{task}-release")
    base_items = {key(i): i for i in base_final["items"]}
    repair_items = {key(i): i for i in repair_final["items"]}
    shared = sorted(set(base_items) & set(repair_items))
    if not shared:
        raise RuntimeError(f"no shared items for {task}")
    base_flags = {k: primary(base_items[k], metric) for k in shared}
    repair_flags = {k: primary(repair_items[k], metric) for k in shared}
    result = {
        "task": task,
        "metric": metric,
        "n_paired": len(shared),
        "baseline_rate": round(sum(base_flags.values()) / len(shared), 4),
        "repaired_rate": round(sum(repair_flags.values()) / len(shared), 4),
        "transitions": transitions(base_flags, repair_flags),
        "mcnemar": mcnemar(base_flags, repair_flags),
        "delta_finished_rate": rate_delta(base_items, repair_items, "finished"),
        "delta_capped_rate": rate_delta(base_items, repair_items, "capped"),
        "delta_generated_tokens": rate_delta(base_items, repair_items, "generated_tokens"),
        "baseline_summary": base_final["summary"],
        "repaired_summary": repair_final["summary"],
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE / "fetched_clean")
    parser.add_argument("--tasks", default="math500,gsm8k,ifbench,ifeval,sampled-math")
    parser.add_argument("--out", type=Path, default=HERE / "AB_RESULTS.json")
    args = parser.parse_args()
    report = {}
    for task in [x for x in args.tasks.split(",") if x]:
        for metric in ("raw", "stop_gated"):
            try:
                report[f"{task}:{metric}"] = pair_task(args.root, task, metric)
            except (FileNotFoundError, RuntimeError) as error:
                report[f"{task}:{metric}"] = {"status": "missing", "error": str(error)}
    blob = json.dumps(report, indent=2)
    args.out.write_text(blob)
    print(blob)


if __name__ == "__main__":
    main()
