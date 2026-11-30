"""Greedy held-out scoring of one model with the RL checks (RL_PLAN §2b gate, §3a specialist gate,
§11 dense v1 gate).

The model is a frozen bf16 Spark (``--init`` directory; ``--weights`` replaces its parameters by name,
so a specialist or SFT ``.pt`` loads into the 1.7B and the transplanted 4B loads from its own directory
with no ``--weights``). Every held-out item is decoded greedily at its own cap with the rollout sampler
and checked exactly as in training (``rl_train.correctness_many`` and the language gate). The report
holds, per pool and per pool/language: n, accuracy (mean chrF++ for translation), closed (ended on an
end token), looped, abstained (closed-book "I don't know"), mean and median generated tokens; plus a few
decoded samples per pool.

Pass rates (``--samples G``, RL data v4): every item is sampled G times at ``--temperature`` instead of
once greedily, and each record carries ``passes`` (correct, finished samples) and ``samples``; accuracy is
then the mean pass rate. ``rl_curate --passrates`` reads the records. ``--shard I/N`` scores every N-th
item from I so the ranks of a pod pair split one file; ``--limit`` takes the first items for a sizing run.

    python -m spark_cpt.rl_score --init DIR [--weights PT] --tokenizer JSON --heldout FILES --out JSON \
        [--pools math,code] [--langs en] [--per-pool N] [--samples G --temperature T] [--shard I/N] [--limit N]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import torch

from spark_cpt import rl_rewards as R
from spark_cpt.rl_select import prompt_ids
from spark_cpt.rl_train import CORRECT, EOS, PAD, abstained_item, correctness_many, language_filter
from spark_cpt.rollout import Sampler, rollout_attention


def arguments(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--init", required=True); p.add_argument("--weights")
    p.add_argument("--tokenizer", required=True); p.add_argument("--heldout", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pools", default=""); p.add_argument("--langs", default="")
    p.add_argument("--per-pool", type=int, default=0, help="at most this many items per pool (0: all)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0, help="used only with --samples above 1")
    p.add_argument("--shard", default="0/1")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--portable", action="store_true")
    return p.parse_args(argv)


def load_items(paths, pools, langs, per_pool):
    keep_lang = language_filter(langs)
    wanted = set(pools.split(",")) if pools else None
    by_pool, seen = defaultdict(list), set()
    for path in str(paths).split(","):
        for line in open(path):
            item = json.loads(line)
            if item["id"] in seen: continue
            if (wanted is None or item["pool"] in wanted) and keep_lang(item["lang"]):
                by_pool[item["pool"]].append(item); seen.add(item["id"])
    items = []
    for pool in sorted(by_pool):
        rows = sorted(by_pool[pool], key=lambda it: hashlib.sha256(it["id"].encode()).digest())
        items += rows[:per_pool] if per_pool else rows
    return items


def shard_of(items, shard="0/1", limit=0):
    """Every N-th item from I (``shard`` "I/N"), then the first ``limit`` (0: all)."""
    index, count = map(int, shard.split("/"))
    items = items[index::count]
    return items[:limit] if limit else items


def summarize(records):
    """Report dict from per-item records (pool, lang, check, score, ok, finished, looped, tokens)."""
    groups = defaultdict(list)
    for r in records:
        groups[r["pool"]].append(r); groups[f"{r['pool']}/{r['lang']}"].append(r)
    report = {}
    for key, rows in sorted(groups.items()):
        n = len(rows)
        tokens = [r["tokens"] for r in rows]
        report[key] = {"n": n,
                       "accuracy": round(sum(r["score"] if r["check"] == "chrf" else float(r["ok"]) for r in rows) / n, 4),
                       "closed": round(sum(r["finished"] for r in rows) / n, 4),
                       "looped": round(sum(r["looped"] for r in rows) / n, 4),
                       "abstained": round(sum(r.get("abstained", False) for r in rows) / n, 4),
                       "mean_tokens": round(sum(tokens) / n, 1), "median_tokens": statistics.median(tokens)}
    return report


def judged(item, result, text, value):
    gate = R.language_gate(text, item.get("target") or item["lang"])
    return {"id": item["id"], "pool": item["pool"], "lang": item["lang"], "check": item["check"],
            "score": float(value * gate), "ok": value * gate >= CORRECT and result["finished"],
            "finished": bool(result["finished"]), "looped": R.looped(text),
            "abstained": abstained_item(item, text), "tokens": len(result["ids"])}


def pass_record(rows):
    """One item's record from its G sampled records: means, plus passes out of samples."""
    n = len(rows)
    record = {k: rows[0][k] for k in ("id", "pool", "lang", "check")}
    record.update(score=sum(r["score"] for r in rows) / n, ok=sum(r["ok"] for r in rows) / n,
                  finished=sum(r["finished"] for r in rows) / n, looped=sum(r["looped"] for r in rows) / n,
                  abstained=sum(r["abstained"] for r in rows) / n, tokens=sum(r["tokens"] for r in rows) / n,
                  passes=sum(r["ok"] for r in rows), samples=n)
    return record


def score(model, tokenizer, items, batch=64, samples_per_item=1, temperature=1.0, seed=0):
    sampler = Sampler(model, eos_ids=(EOS,), pad_id=PAD)
    records, samples = [], defaultdict(list)
    group = max(1, samples_per_item)
    per_call = max(1, batch // group)
    for lo in range(0, len(items), per_call):
        chunk = items[lo:lo + per_call]
        with rollout_attention():
            results = sampler.generate([prompt_ids(it) for it in chunk], [it["cap"] for it in chunk],
                                       group=group, temperature=temperature if group > 1 else 0.0, seed=seed + lo)
        texts = [tokenizer.decode(r["ids"][:-1] if r["finished"] else r["ids"], skip_special_tokens=False)
                 for r in results]
        expanded = [it for it in chunk for _ in range(group)]
        rows = [judged(item, result, text, value) for item, result, text, (value, _)
                in zip(expanded, results, texts, correctness_many(expanded, texts))]
        for i, item in enumerate(chunk):
            mine = rows[i * group:(i + 1) * group]
            records.append(mine[0] if group == 1 else pass_record(mine))
            if len(samples[item["pool"]]) < 3:
                samples[item["pool"]].append({"id": item["id"], "text": texts[i * group][-1500:]})
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return records, samples


def main(argv=None):
    a = arguments(argv)
    from tokenizers import Tokenizer
    from spark_cpt.train import build_model
    begin = time.time()
    if torch.cuda.is_available(): torch.cuda.set_device(0)
    model, _ = build_model(SimpleNamespace(portable=a.portable, precision="bf16", init=a.init), 32768, path=a.init)
    if a.weights:
        state = torch.load(a.weights, map_location="cpu", weights_only=False)["model"]
        with torch.no_grad():
            for name, parameter in model.named_parameters(): parameter.copy_(state[name])
        del state
    tok = Tokenizer.from_file(a.tokenizer)
    items = shard_of(load_items(a.heldout, a.pools, a.langs, a.per_pool), a.shard, a.limit)
    started = time.time()
    records, samples = score(model, tok, items, a.batch, a.samples, a.temperature)
    generating = time.time() - started
    out = {"init": a.init, "weights": a.weights, "heldout": a.heldout, "items": len(items),
           "samples_per_item": a.samples, "temperature": a.temperature if a.samples > 1 else 0.0, "shard": a.shard,
           "seconds": round(time.time() - begin, 1), "generate_seconds": round(generating, 1),
           "generated_tokens": round(sum(r["tokens"] * r.get("samples", 1) for r in records)),
           "report": summarize(records), "samples": samples}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    with open(Path(a.out).with_suffix(".items.jsonl"), "w") as h:
        for r in records: h.write(json.dumps(r) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "samples"}, ensure_ascii=False)[:4000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
