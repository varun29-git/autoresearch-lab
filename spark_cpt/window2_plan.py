"""Window-2 v5 data plan: 20B tokens with an explicit source and Indic stratum mix.

Half English, half Indic. English web is 40% of English; the rest is code,
math and STEM. Each Indic language has a token budget split into native text,
translated QA (DQA), translated web, and the Specialized family, whose
children are targeted explicitly (math textbooks, STEM-SFT, multiple choice,
code concepts, wiki rewrite; no RQA). Latin-script children are capped by
their unused pools and the excess moves to the native-script sibling.

Only jobs untouched by window 1 are eligible, so the two windows share no
source job. The packer receives just those jobs; its historical stratum
weights therefore equal the unused pools, and conversion covers each stratum
in the packer's seed order with a margin for duplicates and holdouts.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from production.packing_worker import fingerprint

READINESS = Path("/Users/varundaiya/terminus-pretraining-readiness")
ALL_JOBS = READINESS / "2026-11-07/next-dense-queue/ALL_JOBS.jsonl"
SPECIALIZED = "Specialized-native-and-Latin-family"
B = 1_000_000_000

ENGLISH = {
    "ClimbMix": 4.000,
    "Code v2 `Synthetic-Rewriting`": 0.869, "Code v2 `Synthetic-Question-Answering`": 0.467,
    "UltraData-Code L3": 0.236, "Code v2 `Synthetic-Code-Review`": 0.160,
    "Specialized v1.1 `Code-Concepts`": 0.155, "Code v2 `Synthetic-Transpilation`": 0.065,
    "Code v2 `Synthetic-Student-Teacher`": 0.048,
    "Math 4+": 1.050, "Nemotron-CC-Math-v1 / 4plus_MIND": 0.950,
    "Nemotron-Pretraining-STEM-SFT / one-question": 0.750, "Genesis III, option-level": 0.450,
    "RQA": 0.400, "Specialized v1.1 `Multiple-Choice`": 0.200,
    "Nemotron-Personas-India": 0.200,
}
LANGUAGE_BUDGET = {"hi": 1.55, "kn": 1.55, "ta": 1.50, "gu": 1.45, "te": 1.35, "bn": 1.35, "mr": 1.25}
# native, DQA, wiki, translated web, STEM, code
TIERS = {"hi": (.32, .13, .05, .08, .37, .05), "bn": (.32, .13, .05, .08, .37, .05),
         "ta": (.24, .16, .05, .08, .42, .05),
         **{l: (.26, .15, .05, .11, .38, .05) for l in ("gu", "kn", "mr", "te")}}
NATIVE_SPLIT = {"hi": {"FineWeb-2-native-script": .30, "IndicCorp-v2": .40, "Sangraha-verified": .30}}
NATIVE_DEFAULT = {"IndicCorp-v2": .65, "Sangraha-verified": .35}
WEB_SPLIT = {"Nemotron-CC-v2-HQ": .70, "Nemotron-CC-v2.1-HQ": .30}
STEM_SPLIT = {"Math-Textbooks": .40, "Math-Textbooks-Latn": .06, "STEM-SFT": .36, "STEM-SFT-Latn": .06,
              "Multiple-Choice": .10, "Multiple-Choice-Latn": .02}
CODE_SPLIT = {"Code-Concepts": .85, "Code-Concepts-Latn": .15}
WIKI_SPLIT = {"Wiki-Rewrite": .85, "Wiki-Rewrite-Latn": .15}
SCRIPT = {"hi": "Deva", "mr": "Deva", "bn": "Beng", "gu": "Gujr", "kn": "Knda", "ta": "Taml", "te": "Telu"}
POOL_USE = 0.8


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integer_split(total, weights):
    norm = sum(weights.values())
    raw = {k: total * w / norm for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (out[k] - raw[k], k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def full_tokens(job):
    return sum(p["token_snapshot"]["bytes"] // 2 for p in job.get("parts", []) if not p["validation"])


def stratum_name(lang, child):
    latin = child.endswith("-Latn")
    base = child[:-5] if latin else child
    return f"{lang}-{'Latn' if latin else SCRIPT[lang]}-IN/Nemotron-Pretraining-{base}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", required=True)
    parser.add_argument("--previous", nargs="+", required=True, help="job lists of earlier windows")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", default="spark-v5c4-window2")
    parser.add_argument("--margin", type=float, default=1.45)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    factors = json.loads(Path(args.factors).read_text())
    used = {json.loads(line)["job_id"] for p in args.previous for line in Path(p).read_text().splitlines()}

    jobs = {}
    for line in ALL_JOBS.open():
        job = json.loads(line)
        if job["job_id"] not in used and job.get("kind") != "fresh_native_source":
            jobs.setdefault(job["job_id"], job)
    by_stratum = defaultdict(list)
    for job in jobs.values():
        by_stratum[(job["packing_leaf"], job["packing_stratum"])].append(job)
    pool = defaultdict(int)
    for (leaf, stratum), js in by_stratum.items():
        pool[leaf, stratum] += sum(full_tokens(j) for j in js)

    def ratio(leaf):
        borrow = {"en/Nemotron-CC-Math-v1 / 4plus_MIND": "en/Math 4+"}
        row = factors.get(leaf) or factors.get(borrow.get(leaf, leaf.split("/")[0] + "/Sangraha-verified"))
        return row["new_per_old"]

    def capacity(leaf, stratum=None):
        old = sum(v for (l, s), v in pool.items() if l == leaf and (stratum is None or s == stratum))
        return int(old * ratio(leaf) / args.margin * POOL_USE)

    sources = {f"en/{k}": round(v * B) for k, v in ENGLISH.items()}
    strata_targets = {}
    for lang, budget in LANGUAGE_BUDGET.items():
        native, dqa, wiki, web, stem, code = (round(budget * B * t) for t in TIERS[lang])
        for k, v in integer_split(native, NATIVE_SPLIT.get(lang, NATIVE_DEFAULT)).items():
            sources[f"{lang}/{k}"] = v
        sources[f"{lang}/Nemotron-CC-v2.1-High-Quality-DQA"] = dqa
        for k, v in integer_split(web, WEB_SPLIT).items():
            sources[f"{lang}/{k}"] = v
        leaf = f"{lang}/{SPECIALIZED}"
        children = {}
        for total, split in ((stem, STEM_SPLIT), (code, CODE_SPLIT), (wiki, WIKI_SPLIT)):
            for child, v in integer_split(total, split).items():
                if child.endswith("-Latn"):
                    cap = capacity(leaf, stratum_name(lang, child))
                    if v > cap:
                        children[child[:-5]] = children.get(child[:-5], 0) + v - cap
                        v = cap
                children[child] = children.get(child, 0) + v
        strata_targets[leaf] = {stratum_name(lang, c): v for c, v in sorted(children.items()) if v}
        sources[leaf] = sum(children.values())

    problems = []
    for leaf, target in sources.items():
        if target > capacity(leaf):
            problems.append((leaf, target, capacity(leaf)))
    for leaf, children in strata_targets.items():
        for stratum, target in children.items():
            if target > capacity(leaf, stratum):
                problems.append((stratum, target, capacity(leaf, stratum)))
    if problems:
        raise SystemExit("targets exceed unused pools: " + json.dumps(problems))

    selected = []; summary = {}
    for leaf, target in sorted(sources.items()):
        strata = {s: js for (l, s), js in by_stratum.items() if l == leaf}
        if leaf in strata_targets:
            v5 = strata_targets[leaf]
        else:
            v5 = integer_split(target, {s: sum(full_tokens(j) for j in js) for s, js in strata.items()})
        converted = 0
        for stratum, need in sorted(v5.items()):
            want = need / ratio(leaf) * args.margin; covered = 0
            for job in sorted(strata[stratum], key=lambda j: fingerprint([args.seed, j["job_id"]])):
                if covered >= want:
                    break
                if covered + full_tokens(job) > want:
                    job = job | {"index_prefix_train_tokens": max(1, int(want - covered))}
                selected.append(job)
                covered += min(full_tokens(job), job.get("index_prefix_train_tokens", full_tokens(job)))
            converted += covered
        summary[leaf] = {"target_v5": target, "v5_per_old": ratio(leaf),
                         "converted_old": int(converted), "unused_pool_old": sum(pool[leaf, s] for s in strata)}

    def write_jsonl(name, rows):
        path = out / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows))
        return {"path": str(path), "sha256": sha(path), "rows": len(rows)}

    pack = sorted((j for j in jobs.values() if j["packing_leaf"] in sources), key=lambda j: j["job_id"])
    artifacts = {"pack_jobs": write_jsonl("PACK_JOBS.jsonl", pack),
                 "conversion_jobs": write_jsonl("CONVERSION_JOBS_A.jsonl", sorted(
                     selected, key=lambda j: (-j.get("source_snapshot", {}).get("bytes", 0), j["job_id"])))}
    quotas = {"window2_20b": dict(sorted(sources.items()))}
    (out / "QUOTAS.json").write_text(json.dumps(quotas, indent=1) + "\n")
    # Rare Latin children that run short may refill from the large native math and STEM children.
    packing = {"source_stratum_targets": strata_targets,
               "source_stratum_fallbacks": {leaf: [stratum_name(leaf.split("/")[0], c)
                                                   for c in ("Math-Textbooks", "STEM-SFT")] for leaf in strata_targets},
               "stratum_fallback_max_tokens": {leaf: sources[leaf] // 20 for leaf in strata_targets}}
    (out / "PACKING_EXTRAS.json").write_text(json.dumps(packing, indent=1, ensure_ascii=False) + "\n")
    report = {"schema": "spark_v5_window_plan_v2", "seed": args.seed, "margin": args.margin,
              "inputs": {"all_jobs": sha(ALL_JOBS), "factors": sha(args.factors),
                         "previous": {p: sha(p) for p in args.previous}},
              "total_v5": sum(sources.values()),
              "english_v5": sum(v for k, v in sources.items() if k.startswith("en/")),
              "converted_old": sum(r["converted_old"] for r in summary.values()),
              "artifacts": artifacts, "leaves": summary}
    (out / "WINDOW_PLAN.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("total_v5", "english_v5", "converted_old")} |
                     {"conversion_jobs": len(selected), "pack_jobs": len(pack)}, indent=1))


if __name__ == "__main__":
    main()
