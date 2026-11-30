"""Window-1 v5 data plan: phase quotas, conversion job selection, validation jobs.

Quotas follow the main run's source shares: the first 10B tokens use the
warmup-50B shares and the next 40B the dense-stable shares, each exactly half
English and half Indic. Within each language, translated CC (v2-HQ, v2.1-HQ,
DQA) and Specialized split what the native sources leave, equally.

The packer receives the full main-run job list for these sources, so stratum
weights equal the main run's. Conversion covers, per stratum and in the
packer's own seed order, the window's need in old-tokenizer units divided by
the measured v5-per-old ratio, times a margin for duplicates and holdouts.
Jobs holding the main run's sealed *development* families are added so the
v5 validation set reuses that membership; *final* families stay untouched.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from production.packing_worker import fingerprint

READINESS = Path("/Users/varundaiya/terminus-pretraining-readiness")
WARMUP_PLAN = READINESS / "2026-11-07/warmup-shards/PACKING_PLAN.json"
ALLOCATION = READINESS / "2026-11-07/next-dense-queue/ALLOCATION.json"
ALL_JOBS = READINESS / "2026-11-07/next-dense-queue/ALL_JOBS.jsonl"
EXCLUSIONS = READINESS / "2026-11-06/validation/sealed-v2/training-exclusions.jsonl"
BUCKET = "nemotron-training-data-us-east-1"

CC = ("Nemotron-CC-v2-HQ", "Nemotron-CC-v2.1-HQ", "Nemotron-CC-v2.1-High-Quality-DQA")
SPECIALIZED = "Specialized-native-and-Latin-family"
PHASES = {"warmup10b": (WARMUP_PLAN, 10_000_000_000)}
# Indic language shares: Hindi first, the other six equal (main 1T ratio, 100B:400B).
LANGUAGE_SHARES = {"hi": 0.2, **{l: 0.8 / 6 for l in ("bn", "gu", "kn", "mr", "ta", "te")}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def integer_split(total, weights):
    """Largest-remainder integers summing exactly to total."""
    norm = sum(weights.values())
    raw = {k: total * w / norm for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: (out[k] - raw[k], k))[:total - sum(out.values())]:
        out[k] += 1
    return out


def phase_quotas(source, total):
    """Main-run shares rescaled to ``total``; Indic CC equals Specialized per language."""
    half = total // 2
    english = {k: v for k, v in source.items() if k.startswith("en/")}
    indic = {k: v for k, v in source.items() if not k.startswith("en/")}
    weights = dict(english)
    for lang in sorted({k.split("/")[0] for k in indic}):
        rows = {k.split("/", 1)[1]: v for k, v in indic.items() if k.startswith(lang + "/")}
        scale = LANGUAGE_SHARES[lang] * sum(english.values()) / sum(rows.values())
        rows = {k: v * scale for k, v in rows.items()}
        native = {k: v for k, v in rows.items() if k not in CC and k != SPECIALIZED}
        rest = sum(rows.values()) - sum(native.values())
        cc = {k: v for k, v in rows.items() if k in CC}
        for k, v in native.items():
            weights[f"{lang}/{k}"] = v
        for k, v in cc.items():
            weights[f"{lang}/{k}"] = rest / 2 * v / sum(cc.values())
        weights[f"{lang}/{SPECIALIZED}"] = rest / 2
    quotas = integer_split(half, {k: v for k, v in weights.items() if k.startswith("en/")})
    quotas |= integer_split(half, {k: v for k, v in weights.items() if not k.startswith("en/")})
    return {k: v for k, v in sorted(quotas.items()) if v}


def ratio_for(leaf, factors):
    """Measured v5 tokens per old token; sparse rows borrow the closest measured source."""
    lang, source = leaf.split("/", 1)
    borrow = {"Nemotron-CC-v2.1-High-Quality-DQA": "Nemotron-CC-v2.1-HQ",
              "IndicCorp-v2": "Sangraha-verified",
              "Nemotron-CC-Math-v1 / 4plus_MIND": "Math 4+"}
    for name in (source, borrow.get(source)):
        row = factors.get(f"{lang}/{name}") if name else None
        if row and row["docs"] >= 50:
            return row["new_per_old"], f"{lang}/{name}"
    if source == "FineWeb-2-Latin":
        latin = [r for k, r in factors.items() if k.endswith("/FineWeb-2-Latin")]
        old = sum(r["old_tokens"] for r in latin)
        return sum(r["new_tokens"] for r in latin) / old, "pooled FineWeb-2-Latin"
    row = factors.get(leaf)
    if row:
        return row["new_per_old"], leaf + f" ({row['docs']} docs)"
    raise ValueError("no conversion factor for " + leaf)


def train_tokens(job):
    full = sum(p["token_snapshot"]["bytes"] // 2 for p in job.get("parts", []) if not p["validation"])
    return min(full, job.get("index_prefix_train_tokens", full))


def source_bytes(job):
    return job.get("source_snapshot", {}).get("bytes", job.get("source_bytes", 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factors", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", default="spark-v5c4-window1")
    parser.add_argument("--margin", type=float, default=1.3)
    parser.add_argument("--validation-old-tokens", type=int, default=300_000)
    parser.add_argument("--validation-extra-jobs", type=int, default=4)
    args = parser.parse_args()
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    factors = json.loads(Path(args.factors).read_text())

    sources = {"warmup10b": json.loads(WARMUP_PLAN.read_text())["source_targets"]}
    quotas = {name: phase_quotas(sources[name], total) for name, (_, total) in PHASES.items()}
    leaves = sorted(set().union(*quotas.values()))

    jobs = {}
    for line in ALL_JOBS.open():
        job = json.loads(line)
        if job["packing_leaf"] in leaves:
            jobs.setdefault(job["job_id"], job)
    by_stratum = defaultdict(list)
    for job in jobs.values():
        by_stratum[(job["packing_leaf"], job["packing_stratum"])].append(job)

    token_to_job = {}
    for job in jobs.values():
        for part in job.get("parts", []):
            token_to_job[f"s3://{BUCKET}/{part['token_key']}"] = job["job_id"]
    development = defaultdict(lambda: defaultdict(list))
    with EXCLUSIONS.open() as stream:
        for line in stream:
            family = json.loads(line)
            if family["role"] != "development":
                continue
            for location in family["locations"]:
                job_id = token_to_job.get(location["tokens_uri"])
                if job_id:
                    development[jobs[job_id]["packing_leaf"]][job_id].append(
                        {"family_id": family["family_id"], "doc_id": location["doc_id"],
                         "row_key": location["row_key"], "old_tokens": location["token_count"]})

    selected = {}; stage = {}; summary = {}; families = []
    for leaf in leaves:
        need_v5 = sum(q.get(leaf, 0) for q in quotas.values())
        ratio, basis = ratio_for(leaf, factors)
        need_old = need_v5 / ratio * args.margin
        strata = {s: js for (l, s), js in by_stratum.items() if l == leaf}
        if not strata:
            raise ValueError("no main-run jobs for " + leaf)
        weights = {s: sum(train_tokens(j) if j.get("kind") != "fresh_native_source" else 1 for j in js)
                   for s, js in strata.items()}
        def prefix(old_tokens):
            chosen = []
            for stratum, js in sorted(strata.items()):
                if js[0].get("kind") == "fresh_native_source":
                    chosen.extend(js)
                    continue
                target = old_tokens * weights[stratum] / sum(weights.values()); covered = 0
                for job in sorted(js, key=lambda j: fingerprint([args.seed, j["job_id"]])):
                    if covered >= target:
                        break
                    if covered + train_tokens(job) > target:
                        job = job | {"index_prefix_train_tokens": max(1, int(target - covered))}
                    chosen.append(job); covered += train_tokens(job)
            return chosen
        chosen = prefix(need_old)
        first = chosen
        base = {j["job_id"] for j in chosen}
        validation = []; dev_tokens = 0
        candidates = sorted(development[leaf].items(),
                            key=lambda x: (x[0] not in base, -sum(d["old_tokens"] for d in x[1]), x[0]))
        for job_id, docs in candidates:
            extra = sum(i not in base for i in validation)
            if dev_tokens >= args.validation_old_tokens or (job_id not in base and extra >= args.validation_extra_jobs):
                break
            validation.append(job_id); dev_tokens += sum(d["old_tokens"] for d in docs)
            families.extend({"leaf": leaf, "job_id": job_id, **d} for d in docs)
        for job in first:
            stage[job["job_id"]] = "A"
        for job in chosen:
            selected[job["job_id"]] = job
            stage.setdefault(job["job_id"], "B")
        for job_id in validation:
            selected.setdefault(job_id, jobs[job_id])
            stage.setdefault(job_id, "B")
        ids = base | set(validation)
        summary[leaf] = {
            "quota_v5": {name: q.get(leaf, 0) for name, q in quotas.items()},
            "v5_per_old": round(ratio, 4), "ratio_basis": basis,
            "need_old_with_margin": int(need_old),
            "strata": len(strata), "stock_old_train_tokens": sum(weights.values()),
            "jobs": len(ids), "validation_jobs": len(validation),
            "validation_jobs_outside_quota_prefix": sum(i not in base for i in validation),
            "stage_a_jobs": sum(stage[i] == "A" for i in ids),
            "stage_a_old_train_tokens": sum(train_tokens(selected[i]) for i in ids if stage[i] == "A"),
            "converted_old_train_tokens": sum(train_tokens(selected[i]) for i in ids),
            "source_bytes": sum(source_bytes(jobs[i]) for i in ids),
            "development_documents": sum(len(development[leaf][i]) for i in validation),
            "development_old_tokens": dev_tokens}

    def write_jsonl(name, rows):
        path = out / name
        path.write_text("".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows))
        return {"path": str(path), "sha256": sha(path), "rows": len(rows)}
    # Largest source objects first, so the longest jobs never start last.
    order = lambda j: (-source_bytes(j), j["job_id"])
    artifacts = {"pack_jobs": write_jsonl("PACK_JOBS.jsonl", sorted(jobs.values(), key=lambda j: j["job_id"])),
                 "development_families": write_jsonl("DEVELOPMENT_FAMILIES.jsonl", families)}
    for name in ("A", "B"):
        rows = [j for j in selected.values() if stage[j["job_id"]] == name]
        artifacts[f"conversion_jobs_{name}"] = write_jsonl(
            f"CONVERSION_JOBS_{name}.jsonl", sorted((j for j in rows if j.get("kind") != "fresh_native_source"), key=order))
        artifacts[f"textbook_jobs_{name}"] = write_jsonl(
            f"TEXTBOOK_JOBS_{name}.jsonl", sorted((j for j in rows if j.get("kind") == "fresh_native_source"), key=order))
    (out / "QUOTAS.json").write_text(json.dumps(quotas, indent=1) + "\n")
    totals = Counter()
    for row in summary.values():
        for key in ("jobs", "stage_a_jobs", "stage_a_old_train_tokens", "converted_old_train_tokens",
                    "source_bytes", "development_documents"):
            totals[key] += row[key]
    totals["stage_a_source_bytes"] = sum(source_bytes(j) for j in selected.values() if stage[j["job_id"]] == "A")
    report = {"schema": "spark_v5_window_plan_v1", "seed": args.seed, "margin": args.margin,
              "inputs": {"warmup_plan": sha(WARMUP_PLAN), "allocation": sha(ALLOCATION),
                         "all_jobs": sha(ALL_JOBS), "exclusions": sha(EXCLUSIONS),
                         "factors": sha(args.factors)},
              "phase_totals": {k: sum(v.values()) for k, v in quotas.items()},
              "totals": dict(totals), "artifacts": artifacts, "leaves": summary}
    (out / "WINDOW_PLAN.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("phase_totals", "totals")}, indent=1))


if __name__ == "__main__":
    main()
