"""Window-3 v5 data plan: 12B tokens, native-heavy Indic mix.

Half English, half Indic. English keeps the window-2 proportions. Every Indic
language uses one tier shape: native text 32%, reading QA 16%, wiki 5%,
translated web 8%, STEM 35%, code 4%, so STEM stays near its window-2 share
(37-42%) while the lowest-native languages rise to Hindi's window-2 native
share. Native text
(FineWeb-2 native script, IndicCorp v2, Sangraha verified) may come from source
jobs that earlier windows converted only a prefix of: conversion extends that
prefix, and the packer drops every document already allocated by passing the
merged window-1/2 ledger as its input ledger, so no document repeats. All
other leaves use only jobs untouched by earlier windows.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from production.packing_worker import fingerprint
from spark_cpt.window2_plan import (ALL_JOBS, B, CODE_SPLIT, POOL_USE, SPECIALIZED, STEM_SPLIT,
                                    WEB_SPLIT, WIKI_SPLIT, full_tokens, integer_split, sha,
                                    stratum_name)

# Window-2 English proportions on a 6B half. Specialized multiple-choice is
# exhausted, so its 0.120B moves to Genesis III option-level.
ENGLISH = {
    "ClimbMix": 2.400,
    "Code v2 `Synthetic-Rewriting`": 0.521, "Code v2 `Synthetic-Question-Answering`": 0.280,
    "UltraData-Code L3": 0.142, "Code v2 `Synthetic-Code-Review`": 0.096,
    "Specialized v1.1 `Code-Concepts`": 0.093, "Code v2 `Synthetic-Transpilation`": 0.039,
    "Code v2 `Synthetic-Student-Teacher`": 0.029,
    "Math 4+": 0.630, "Nemotron-CC-Math-v1 / 4plus_MIND": 0.570,
    "Nemotron-Pretraining-STEM-SFT / one-question": 0.450, "Genesis III, option-level": 0.390,
    "RQA": 0.240,
    "Nemotron-Personas-India": 0.120,
}
LANGUAGE_BUDGET = {"hi": 0.93, "kn": 0.93, "ta": 0.90, "gu": 0.87, "te": 0.81, "bn": 0.81, "mr": 0.75}
NATIVE = ("FineWeb-2-native-script", "IndicCorp-v2", "Sangraha-verified")
LEDGERS = [
    "s3://nemotron-training-data-us-east-1/spark-cpt/v5c4-warmup10b-20261118/packing-r2/audit/selected.sqlite",
    "s3://nemotron-training-data-us-east-1/spark-cpt/v5c4-window2-20b-20261119/packing-f3/audit/selected.sqlite",
]


# native, DQA, wiki, translated web, STEM, code
TIERS = (.32, .16, .05, .08, .35, .04)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", required=True)
    parser.add_argument("--previous", nargs="+", required=True, help="job lists of earlier windows")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", default="spark-v5c4-window3")
    parser.add_argument("--margin", type=float, default=1.45)
    parser.add_argument("--tiers", type=float, nargs=6, default=TIERS,
                        metavar=("NATIVE", "DQA", "WIKI", "WEB", "STEM", "CODE"))
    parser.add_argument("--english", help="JSON file of English source targets in billions (default: ENGLISH)")
    parser.add_argument("--stem-split", help="JSON file replacing the window-2 STEM_SPLIT")
    args = parser.parse_args()
    if abs(sum(args.tiers) - 1) > 1e-9:
        raise SystemExit("tiers must sum to 1")
    english = json.loads(Path(args.english).read_text()) if args.english else ENGLISH
    stem_split = json.loads(Path(args.stem_split).read_text()) if args.stem_split else STEM_SPLIT
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    factors = json.loads(Path(args.factors).read_text())
    prior = defaultdict(int)
    for p in args.previous:
        for line in Path(p).read_text().splitlines():
            job = json.loads(line)
            converted = min(full_tokens(job), job.get("index_prefix_train_tokens", full_tokens(job)))
            prior[job["job_id"]] = max(prior[job["job_id"]], converted)

    def native(leaf):
        return leaf.split("/", 1)[1] in NATIVE

    jobs = {}
    for line in ALL_JOBS.open():
        job = json.loads(line)
        if job.get("kind") == "fresh_native_source" or job["job_id"] in jobs:
            continue
        if job["job_id"] in prior and not native(job["packing_leaf"]):
            continue
        jobs[job["job_id"]] = job

    def unseen(job):
        return full_tokens(job) - prior.get(job["job_id"], 0)

    by_stratum = defaultdict(list)
    for job in jobs.values():
        if unseen(job) > 0:
            by_stratum[(job["packing_leaf"], job["packing_stratum"])].append(job)
    pool = defaultdict(int)
    for (leaf, stratum), js in by_stratum.items():
        pool[leaf, stratum] += sum(unseen(j) for j in js)

    def ratio(leaf):
        borrow = {"en/Nemotron-CC-Math-v1 / 4plus_MIND": "en/Math 4+"}
        row = factors.get(leaf) or factors.get(borrow.get(leaf, leaf.split("/")[0] + "/Sangraha-verified"))
        return row["new_per_old"]

    def capacity(leaf, stratum=None):
        old = sum(v for (l, s), v in pool.items() if l == leaf and (stratum is None or s == stratum))
        return int(old * ratio(leaf) / args.margin * POOL_USE)

    sources = {f"en/{k}": round(v * B) for k, v in english.items()}
    strata_targets = {}
    for lang, budget in LANGUAGE_BUDGET.items():
        nat, dqa, wiki, web, stem, code = (round(budget * B * t) for t in args.tiers)
        split = {k: capacity(f"{lang}/{k}") for k in NATIVE if capacity(f"{lang}/{k}") > 0}
        for k, v in integer_split(nat, split).items():
            sources[f"{lang}/{k}"] = v
        sources[f"{lang}/Nemotron-CC-v2.1-High-Quality-DQA"] = dqa
        if web:
            for k, v in integer_split(web, WEB_SPLIT).items():
                sources[f"{lang}/{k}"] = v
        leaf = f"{lang}/{SPECIALIZED}"
        children = {}
        for total, split in ((stem, stem_split), (code, CODE_SPLIT), (wiki, WIKI_SPLIT)):
            for child, v in integer_split(total, split).items():
                if child.endswith("-Latn"):
                    cap = capacity(leaf, stratum_name(lang, child))
                    if v > cap:
                        children[child[:-5]] = children.get(child[:-5], 0) + v - cap
                        v = cap
                children[child] = children.get(child, 0) + v
        strata_targets[leaf] = {stratum_name(lang, c): v for c, v in sorted(children.items()) if v}
        sources[leaf] = sum(children.values())

    problems = [(leaf, t, capacity(leaf)) for leaf, t in sources.items() if t > capacity(leaf)]
    problems += [(s, t, capacity(leaf, s)) for leaf, children in strata_targets.items()
                 for s, t in children.items() if t > capacity(leaf, s)]
    if problems:
        raise SystemExit("targets exceed unused pools: " + json.dumps(problems))

    selected = []; summary = {}
    for leaf, target in sorted(sources.items()):
        strata = {s: js for (l, s), js in by_stratum.items() if l == leaf}
        if leaf in strata_targets:
            v5 = strata_targets[leaf]
        else:
            v5 = integer_split(target, {s: sum(unseen(j) for j in js) for s, js in strata.items()})
        converted = 0; extended = 0
        for stratum, need in sorted(v5.items()):
            want = need / ratio(leaf) * args.margin; covered = 0
            for job in sorted(strata[stratum], key=lambda j: fingerprint([args.seed, j["job_id"]])):
                if covered >= want:
                    break
                take = min(unseen(job), int(want - covered)) or 1
                start = prior.get(job["job_id"], 0)
                if start + take < full_tokens(job):
                    job = job | {"index_prefix_train_tokens": start + take}
                else:
                    job = {k: v for k, v in job.items() if k != "index_prefix_train_tokens"}
                extended += bool(start)
                selected.append(job)
                covered += take
            converted += covered
        summary[leaf] = {"target_v5": target, "v5_per_old": ratio(leaf), "converted_new_old": int(converted),
                         "extended_prefix_jobs": extended, "unseen_pool_old": sum(pool[leaf, s] for s in strata)}

    def write_jsonl(name, rows):
        path = out / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows))
        return {"path": str(path), "sha256": sha(path), "rows": len(rows)}

    pack = sorted((j for j in jobs.values() if j["packing_leaf"] in sources), key=lambda j: j["job_id"])
    artifacts = {"pack_jobs": write_jsonl("PACK_JOBS.jsonl", pack),
                 "conversion_jobs": write_jsonl("CONVERSION_JOBS_A.jsonl", sorted(
                     selected, key=lambda j: (-j.get("source_snapshot", {}).get("bytes", 0), j["job_id"])))}
    (out / "QUOTAS.json").write_text(json.dumps({"window3_12b": dict(sorted(sources.items()))}, indent=1) + "\n")
    packing = {"source_stratum_targets": strata_targets,
               "source_stratum_fallbacks": {leaf: [stratum_name(leaf.split("/")[0], c)
                                                   for c in ("Math-Textbooks", "STEM-SFT")] for leaf in strata_targets},
               "stratum_fallback_max_tokens": {leaf: sources[leaf] // 20 for leaf in strata_targets},
               "exclusion_ledgers": LEDGERS}
    (out / "PACKING_EXTRAS.json").write_text(json.dumps(packing, indent=1, ensure_ascii=False) + "\n")
    report = {"schema": "spark_v5_window_plan_v3", "seed": args.seed, "margin": args.margin,
              "indic_tiers": dict(zip(("native", "dqa", "wiki", "translated_web", "stem", "code"), args.tiers)),
              "stem_split": stem_split,
              "inputs": {"all_jobs": sha(ALL_JOBS), "factors": sha(args.factors),
                         "previous": {p: sha(p) for p in args.previous}},
              "total_v5": sum(sources.values()),
              "english_v5": sum(v for k, v in sources.items() if k.startswith("en/")),
              "converted_new_old": sum(r["converted_new_old"] for r in summary.values()),
              "artifacts": artifacts, "leaves": summary}
    (out / "WINDOW_PLAN.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("total_v5", "english_v5", "converted_new_old")} |
                     {"conversion_jobs": len(selected), "pack_jobs": len(pack)}, indent=1))


if __name__ == "__main__":
    main()
