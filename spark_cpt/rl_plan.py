"""Decisions of the specialist RL chain (RL_PLAN §2, §2b, §3a, §11), one place for the specialist table.

Commands (each reads and writes JSON; the chain calls them between GPU jobs):

``gate-split``  English gate set: 200 math, 150 science, 100 tools and 100 customer items taken from the
                train pools (their ids are excluded from every specialist), plus the code, instruction and
                knowledge held-out items in English.
``gate``        Spark-X2.6-4B against the final SFT model on the gate set. The 4B passes a domain when its
                accuracy beats SFT's, it closes at least 95% of its answers and loops on at most 1%.
``queue``       One GPU's specialists with run and scoring deadlines, the original hours scaled into the
                time left. GPU A: math 16 h, code 10 h, science 12 h, reading/knowledge 10 h. GPU B: customer
                18 h, function calling 12 h, instructions 18 h. When the 4B passes math, the math hours go to
                Indic STEM (Indic math and science); when it passes code, the code hours do too; when it passes
                science, the science specialist trains the Indic languages only.
``routes``      The OPD teacher of every (pool, English / Indic) bucket: the passing candidate with the best
                held-out accuracy among the SFT model, the specialists that trained the pool (closed >= 95%,
                loops <= max(1%, SFT's), accuracy not below SFT's) and, for English buckets, the 4B (when it
                passed the same closure and loop limits). Writes the OPD mix with the §11 shares.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

SPECIALISTS = {
    "math": {"gpu": "A", "hours": 16, "mix": {"math": 1.0}, "langs": "", "modes": "high=0.5,low=0.3,off=0.2", "kl": 0.0},
    "indic_stem": {"gpu": "A", "hours": 0, "mix": {"math": 0.6, "science": 0.4}, "langs": "!en",
                   "modes": "high=0.5,low=0.3,off=0.2", "kl": 0.0},
    "code": {"gpu": "A", "hours": 10, "mix": {"code": 1.0}, "langs": "en", "modes": "high=0.4,low=0.4,off=0.2", "kl": 0.0},
    "science": {"gpu": "A", "hours": 12, "mix": {"science": 1.0}, "langs": "", "modes": "high=0.5,low=0.3,off=0.2",
                "kl": 3e-4},
    "knowledge": {"gpu": "A", "hours": 10, "mix": {"knowledge": 0.7, "translation": 0.3}, "langs": "",
                  "modes": "low=0.6,off=0.4", "kl": 1e-3},
    "customer": {"gpu": "B", "hours": 18, "mix": {"customer": 1.0}, "langs": "", "modes": "off=0.6,low=0.4", "kl": 1e-3},
    "tools": {"gpu": "B", "hours": 12, "mix": {"tools": 1.0}, "langs": "", "modes": "low=0.5,off=0.5", "kl": 1e-3},
    "instructions": {"gpu": "B", "hours": 18, "mix": {"instructions": 1.0}, "langs": "", "modes": "off=0.6,low=0.4",
                     "kl": 1e-3},
}
GATE_DOMAINS = ("math", "code", "science")
GATE_TAKE = {"math": 200, "science": 150, "tools": 100, "customer": 100}
SCORE_HOURS = 0.75
CLOSED, LOOPED = 0.95, 0.01
# §11 OPD shares by (pool, language group); "all" covers both groups.
OPD_SHARES = {("math", "en"): 0.14, ("code", "en"): 0.08, ("math", "indic"): 0.06, ("science", "indic"): 0.04,
              ("science", "en"): 0.10, ("knowledge", "all"): 0.07, ("translation", "all"): 0.03,
              ("customer", "all"): 0.18, ("tools", "all"): 0.12, ("instructions", "all"): 0.18}


def utc(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def iso(moment):
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def group(lang):
    return "en" if lang == "en" else "indic"


def read_jsonl(paths):
    for path in filter(None, str(paths).split(",")):
        for line in open(path):
            yield json.loads(line)


# ---- gate set ---------------------------------------------------------------------------------
def gate_split(train, heldout, out):
    rank = lambda it: hashlib.sha256(("gate:" + it["id"]).encode()).digest()
    chosen = {pool: [] for pool in GATE_TAKE}
    for item in read_jsonl(train):
        if item["lang"] == "en" and item["pool"] in GATE_TAKE:
            chosen[item["pool"]].append(item)
    rows = []
    for pool, take in GATE_TAKE.items():
        rows += sorted(chosen[pool], key=rank)[:take]
    rows += [it for it in read_jsonl(heldout) if it["lang"] == "en" and it["pool"] in ("code", "instructions", "knowledge")]
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as h:
        for it in rows: h.write(json.dumps(it, ensure_ascii=False) + "\n")
    counts = {}
    for it in rows: counts[it["pool"]] = counts.get(it["pool"], 0) + 1
    return counts


# ---- 4B gate ----------------------------------------------------------------------------------
def gate(sft_report, teacher_report):
    sft, big = sft_report["report"], teacher_report["report"]
    result = {}
    for key in sorted(set(sft) & set(big)):
        if not key.endswith("/en"):
            continue
        pool, s, t = key[:-3], sft[key], big[key]
        result[pool] = {"sft": s["accuracy"], "4b": t["accuracy"], "4b_closed": t["closed"], "4b_looped": t["looped"],
                        "n": t["n"], "clean": t["closed"] >= CLOSED and t["looped"] <= LOOPED,
                        "passes": t["accuracy"] > s["accuracy"] and t["closed"] >= CLOSED and t["looped"] <= LOOPED}
    return {"domains": {d: bool(result.get(d, {}).get("passes")) for d in GATE_DOMAINS}, "pools": result}


# ---- queues -----------------------------------------------------------------------------------
def plan_queue(gpu, gate_result, start, end):
    passed = (gate_result or {}).get("domains", {})
    if gpu == "A":
        slots = []
        for name, hours in (("math", 16), ("code", 10), ("science", 12), ("knowledge", 10)):
            if name in ("math", "code") and passed.get(name):
                stem = next((s for s in slots if s["name"] == "indic_stem"), None)
                if stem: stem["hours"] += hours
                else: slots.append({"name": "indic_stem", "hours": hours})
                continue
            slots.append({"name": name, "hours": hours})
        for s in slots:
            if s["name"] == "science" and passed.get("science"): s["langs"] = "!en"
    else:
        slots = [{"name": n, "hours": SPECIALISTS[n]["hours"]} for n in ("customer", "tools", "instructions")]
    total = sum(s["hours"] for s in slots)
    budget = (end - start).total_seconds() / 3600 - SCORE_HOURS * len(slots)
    if budget <= 0:
        raise ValueError(f"no time left for GPU {gpu}: {start} to {end}")
    scale, at = budget / total, start
    for s in slots:
        spec = SPECIALISTS[s["name"]]
        s.update({k: spec[k] for k in ("mix", "modes", "kl")})
        s.setdefault("langs", spec["langs"])
        hours = s["hours"] * scale
        s["hours"] = round(hours, 2)
        at = at + timedelta(hours=hours); s["deadline"] = iso(at)
        at = at + timedelta(hours=SCORE_HOURS); s["score_by"] = iso(at)
    return {"gpu": gpu, "scale": round(scale, 3), "start": iso(start), "end": iso(end), "slots": slots}


# ---- OPD routes -------------------------------------------------------------------------------
def routes(sft_report, specialist_reports, teacher_report=None, gate_result=None):
    """``specialist_reports``: {name: (pools it trained, langs filter, score report)}.

    The 4B only teaches English buckets of gate domains it passed: it knows neither our identity nor our
    customer/tool formats, and its Indic rows are untrained means."""
    sft = sft_report["report"]
    passed = {d for d, ok in ((gate_result or {}).get("domains") or {}).items() if ok}
    chosen, table = {}, {}
    for (pool, grp), share in OPD_SHARES.items():
        groups = ("en", "indic") if grp == "all" else (grp,)
        for g in groups:
            key = f"{pool}@{g}"
            base = _group_stats(sft, pool, g)
            if base is None:
                continue
            candidates = [("sft", base["accuracy"], True, "")]
            for name, (pools, langs, report) in specialist_reports.items():
                if pool not in pools or not _covers(langs, g):
                    continue
                stats = _group_stats(report["report"], pool, g)
                if stats is None:
                    continue
                ok = (stats["closed"] >= CLOSED and stats["looped"] <= max(LOOPED, base["looped"])
                      and stats["accuracy"] >= base["accuracy"])
                candidates.append((name, stats["accuracy"], ok, f"closed {stats['closed']}, looped {stats['looped']}"))
            if teacher_report and g == "en" and pool in passed:
                stats = _group_stats(teacher_report["report"], pool, g)
                if stats is not None:
                    ok = stats["closed"] >= CLOSED and stats["looped"] <= LOOPED
                    candidates.append(("4b", stats["accuracy"], ok, f"closed {stats['closed']}, looped {stats['looped']}"))
            passing = [c for c in candidates if c[2]]
            best = max(passing, key=lambda c: (c[1], c[0] not in ("sft", "4b")))
            chosen[key] = best[0]
            table[key] = {"teacher": best[0], "share": share / len(groups),
                          "candidates": [{"name": c[0], "accuracy": c[1], "passes": c[2], "note": c[3]} for c in candidates]}
    total = sum(t["share"] for t in table.values())
    for t in table.values(): t["share"] = round(t["share"] / total, 4)
    specialist_share = sum(t["share"] for t in table.values() if t["teacher"] not in ("sft", "4b"))
    return {"routes": chosen, "table": table, "specialist_share": round(specialist_share, 4),
            "mix": ",".join(f"{k}={t['share']}" for k, t in sorted(table.items()))}


def _group_stats(report, pool, g):
    rows = [v for k, v in report.items() if k.startswith(pool + "/") and (k.endswith("/en") == (g == "en"))]
    n = sum(r["n"] for r in rows)
    if not n:
        return None
    mean = lambda key: sum(r[key] * r["n"] for r in rows) / n
    return {"n": n, "accuracy": round(mean("accuracy"), 4), "closed": round(mean("closed"), 4),
            "looped": round(mean("looped"), 4)}


def _covers(langs, g):
    if not langs: return True
    if langs.startswith("!"): return not (g == "en" and "en" in langs[1:].split(","))
    return ("en" in langs.split(",")) if g == "en" else any(l != "en" for l in langs.split(","))


def teacher_weights(source, target):
    """bf16 copy of a run's ``model-best.pt`` parameters (what an OPD teacher loads; half the disk)."""
    import torch
    state = torch.load(source, map_location="cpu", weights_only=False)
    small = {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state["model"].items()}
    tmp = Path(str(target) + ".tmp")
    torch.save({"model": small, "state": state.get("state"), "eval": state.get("eval")}, tmp)
    tmp.replace(target)
    return {"tensors": len(small), "bytes": Path(target).stat().st_size}


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("teacher-weights"); s.add_argument("--source", required=True); s.add_argument("--target", required=True)
    s = sub.add_parser("gate-split"); s.add_argument("--train", required=True); s.add_argument("--heldout", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("gate"); s.add_argument("--sft", required=True); s.add_argument("--teacher", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("queue"); s.add_argument("--gpu", choices=("A", "B"), required=True)
    s.add_argument("--gate"); s.add_argument("--start", required=True); s.add_argument("--end", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("routes"); s.add_argument("--sft", required=True); s.add_argument("--teacher")
    s.add_argument("--specialists", required=True, help="JSON {name: {pools, langs, report}}")
    s.add_argument("--gate"); s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    load = lambda path: json.loads(Path(path).read_text())
    if a.command == "teacher-weights":
        print(json.dumps(teacher_weights(a.source, a.target))); return 0
    if a.command == "gate-split":
        result = gate_split(a.train, a.heldout, a.out)
        print(json.dumps(result)); return 0
    if a.command == "gate":
        result = gate(load(a.sft), load(a.teacher))
    elif a.command == "queue":
        gate_result = load(a.gate) if a.gate and Path(a.gate).exists() else None
        result = plan_queue(a.gpu, gate_result, utc(a.start), utc(a.end))
    else:
        listed = load(a.specialists)
        reports = {n: (v["pools"], v.get("langs", ""), load(v["report"])) for n, v in listed.items()
                   if Path(v["report"]).exists()}
        result = routes(load(a.sft), reports, load(a.teacher) if a.teacher and Path(a.teacher).exists() else None,
                        load(a.gate) if a.gate and Path(a.gate).exists() else None)
    Path(a.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
