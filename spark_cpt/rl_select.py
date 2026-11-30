"""Select the RL prompt set from the packed SFT shards (RL_PLAN §2, §3a).

A counting pass over the segment metadata sizes each (pool, language, thinking mode) stratum; a
second pass keeps the lowest-hash candidates of each, enough to fill its quota after drops, and the
chosen rows are decoded once. An item is the exact token prefix the SFT row trained on (BOS,
system, tools, history, the generation prompt and its ``<think>`` / ``</think>`` opener, with the
row's own thinking mode), the gold check taken from the trained answer, and the length of that
trained answer (the teacher's trace and reply). Nothing else is stored, so the set is small.
For tool and customer rows the trained turn is the last one that calls a tool, so multi-turn
episodes that end in a text reply still give a checkable call. No tool runs during RL, so math,
science and translation prompts lose the system turn's tool block (many English math rows offer a
Python tool) and are solved by reasoning alone; one whose history already used a tool is dropped.

Per-problem cap (§3a): three times the teacher's length, at least FLOOR[mode], at most
CEILING[pool, mode]. A problem whose teacher needed more than its ceiling stays SFT-only.
Translation caps at twice the teacher, 512 to 4096. Prompts over MAX_PROMPT tokens are skipped.
Held-out rows are the lowest-hash rows of each stratum (HELDOUT per pool and language, split by
mode); they are never trained.

    rl_select.py SFT_ROOT OUT TOKENIZER [BENCH_ROOT]
"""
from __future__ import annotations

import base64
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from spark_cpt.rl_extract import STAGES, gold_for, grams, messages_of, pool_of, tool_specs

LANGS = ("en", "hi", "bn", "ta", "te", "kn", "mr", "gu")
# Train rows per pool and the English share; the rest splits evenly over the seven Indic languages.
TARGET = {"math": (40000, 0.4), "science": (16000, 0.375), "tools": (20000, 0.6), "customer": (10000, 0.4),
          "translation": (14000, 0.125)}
# Thinking-mode split inside a (pool, language); translation rows are all "off".
MODE_SHARE = {"high": 0.5, "low": 0.25, "off": 0.25}
CALL_POOLS = ("tools", "customer")
# No tool runs inside RL, so these pools are solved without the tools their SFT rows offered.
TOOLLESS_POOLS = ("math", "science", "translation")
TOOL_BLOCK = re.compile(r"\n\n## Tools\nYou have access to the following functions:\n<tools>.*?</tools>"
                        r"(?=<｜end▁of▁sentence｜>)", re.S)
HELDOUT = 25
# Candidates decoded per wanted row: many rows fail the gold check or the length limits.
OVERSAMPLE = {"tools": 6.0, "customer": 6.0}
DEFAULT_OVERSAMPLE = 2.0
MAX_PROMPT = 4096
FLOOR = {"high": 1024, "low": 1024, "off": 512}
CEILING = {("math", "high"): 8192, ("science", "high"): 6144, ("tools", "high"): 4096,
           ("customer", "high"): 4096}
DEFAULT_CEILING = {"high": 4096, "low": 2048, "off": 2048}


def unit_hash(text):
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") / 2 ** 64


def cap_for(pool, mode, teacher):
    """Token cap for one problem, or None when the teacher's answer is over the ceiling."""
    if pool == "translation":
        return None if teacher > 2048 else min(4096, max(512, 2 * teacher))
    ceiling = CEILING.get((pool, mode), DEFAULT_CEILING.get(mode, 2048))
    if teacher > ceiling:
        return None
    return min(ceiling, max(FLOOR.get(mode, 1024), math.ceil(3 * teacher)))


def quota(pool, lang, mode=None):
    """Train rows wanted for (pool, language), or for one thinking mode of it."""
    total, english = TARGET[pool]
    rows = total * english if lang == "en" else total * (1 - english) / (len(LANGS) - 1)
    if mode is None or pool == "translation":
        return round(rows)
    return round(rows * MODE_SHARE.get(mode, 0.0))


def held_quota(pool, mode):
    return HELDOUT if pool == "translation" else round(HELDOUT * MODE_SHARE.get(mode, 0.0))


def documents(sft_root):
    """(stage, shard path, row, segment index, segment) for every RL-pool segment with a trained turn."""
    for cap in STAGES:
        shard_dir = Path(sft_root) / f"stage-{cap}" / "shards"
        for meta_path in sorted(shard_dir.glob("part-*.segments.jsonl")):
            offsets = np.fromfile(meta_path.with_name(meta_path.name.replace(".segments.jsonl", ".offsets.uint64")),
                                  dtype="<u8")
            raw = meta_path.read_bytes()
            for row in range(len(offsets) - 1):
                descriptor = json.loads(raw[int(offsets[row]):int(offsets[row + 1])])
                for index, seg in enumerate(descriptor["segments"]):
                    doc = seg["document"]
                    pool = pool_of(doc["source"], doc["lang"])
                    if pool in TARGET and seg["loss_spans"] and doc["lang"] in LANGS:
                        yield pool, cap, str(meta_path), row, index, doc
            del raw


def stratum(pool, doc):
    return pool, doc["lang"], "off" if pool == "translation" else doc["mode"]


def candidates(sft_root):
    """{(pool, lang, mode): [(hash, id, stage, shard path, row, segment index)]} and the documents per
    stratum. The first pass counts, the second keeps each stratum's lowest hashes, enough to fill it."""
    counts = defaultdict(int)
    for pool, _, _, _, _, doc in documents(sft_root):
        counts[stratum(pool, doc)] += 1
    rate = {}
    for (pool, lang, mode), count in counts.items():
        want = (held_quota(pool, mode) + quota(pool, lang, mode)) * OVERSAMPLE.get(pool, DEFAULT_OVERSAMPLE)
        rate[pool, lang, mode] = min(1.0, want / max(count, 1))
    print(json.dumps({"counted": {"/".join(k): v for k, v in sorted(counts.items())}}), flush=True)
    found, seen_ids = defaultdict(list), set()
    for pool, cap, meta_path, row, index, doc in documents(sft_root):
        key = stratum(pool, doc)
        h = unit_hash(doc["id"])
        if h < rate[key] and doc["id"] not in seen_ids:
            seen_ids.add(doc["id"])
            found[key].append((h, doc["id"], cap, meta_path, row, index))
    print(json.dumps({"candidates": sum(map(len, found.values()))}), flush=True)
    return found, dict(counts)


def trained_turn(tok, ids, spans, pool):
    """(start, end) of the trained turn to learn: the last one, or for tool pools the last that calls a tool."""
    if pool not in CALL_POOLS:
        return spans[-1]
    for lo, hi in reversed(spans):
        if "<tool_call>" in tok.decode(ids[lo:hi].tolist(), skip_special_tokens=False):
            return lo, hi
    return None


def without_tools(tok, prompt):
    """The prompt re-encoded with the system turn's tool block removed, or None if tools were used in it."""
    text = tok.decode(prompt.tolist(), skip_special_tokens=False)
    stripped = TOOL_BLOCK.sub("", text, count=1)
    if "<|Tool|>" in stripped or "<tool_call>" in stripped:
        return None
    if stripped == text:
        return prompt
    return np.asarray(tok.encode(stripped, add_special_tokens=False).ids, dtype=prompt.dtype)


def decode_item(tok, payload, descriptor, index, pool, banned):
    seg = descriptor["segments"][index]
    doc = seg["document"]
    ids = payload[seg["start"]:seg["end"]]
    turn = trained_turn(tok, ids, seg["loss_spans"], pool)
    if turn is None:
        return None, "no_gold"
    lo, hi = turn
    prompt, teacher = ids[:lo], hi - lo
    if pool in TOOLLESS_POOLS:
        prompt = without_tools(tok, prompt)
        if prompt is None:
            return None, "tool_history"
    if len(prompt) > MAX_PROMPT:
        return None, "long_prompt"
    cap = cap_for(pool, doc["mode"], teacher)
    if cap is None:
        return None, "over_ceiling"
    text = tok.decode(ids[:hi].tolist(), skip_special_tokens=False)
    parsed = messages_of(text)
    if parsed is None:
        return None, "no_split"
    messages, answer = parsed
    check, gold = gold_for(pool, answer)
    if check is None or check == "reference":
        return None, "no_gold"
    user = " ".join(m["content"] for m in messages if m["role"] == "user")
    if banned and any(hash(g) in banned for g in grams(user)):
        return None, "contaminated"
    from spark_cpt.target_language import target_language
    try:
        _, target = target_language(messages, doc["lang"])
    except Exception:
        target = doc["lang"]
    item = {"id": doc["id"], "pool": pool, "lang": doc["lang"], "target": target or doc["lang"],
            "source": doc["source"], "mode": doc["mode"], "check": check, "gold": gold,
            "teacher_tokens": int(teacher), "cap": int(cap), "prompt_tokens": int(len(prompt)),
            "prompt": base64.b64encode(np.asarray(prompt, dtype="<u2").tobytes()).decode()}
    specs = tool_specs(text) if pool not in TOOLLESS_POOLS else None
    if specs:
        item["tools"] = specs
    return item, None


def benchmark_grams(root):
    """Hashed 13-grams of every benchmark test question under ``root`` (any depth) and the sets used."""
    import pyarrow.parquet as pq
    banned, used = set(), set()
    for path in sorted(Path(root).glob("**/test/*.parquet")):
        names = set(pq.read_schema(path).names)
        cols = [c for c in ("question", "original_question", "flores_passage") if c in names]
        if "question" not in cols:
            continue
        for row in pq.read_table(path, columns=cols).to_pylist():
            for key in cols:
                if row.get(key):
                    banned.update(hash(g) for g in grams(row[key]))
        used.add(str(path.parent.parent.relative_to(root)))
    return banned, sorted(used)


def prompt_ids(item):
    return np.frombuffer(base64.b64decode(item["prompt"]), dtype="<u2").astype(np.int64).tolist()


def select(sft_root, out_root, tokenizer_path, indic_root=None):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    banned, used = benchmark_grams(indic_root) if indic_root else (set(), [])
    print(json.dumps({"benchmark_grams": len(banned), "benchmarks": used}), flush=True)
    found, counts = candidates(sft_root)
    by_shard = defaultdict(list)
    for (pool, lang, mode), rows in found.items():
        rows.sort()
        for rank, (h, doc_id, cap, meta_path, row, index) in enumerate(rows):
            by_shard[meta_path].append(dict(pool=pool, lang=lang, mode=mode, rank=rank, id=doc_id, cap=cap,
                                            row=row, index=index))
    kept, dropped = defaultdict(list), defaultdict(int)
    for meta_path, entries in sorted(by_shard.items()):
        stem = meta_path[:-len(".segments.jsonl")]
        payload = np.memmap(stem + ".uint16", dtype="<u2", mode="r").reshape(-1, entries[0]["cap"])
        offsets = np.fromfile(stem + ".offsets.uint64", dtype="<u8")
        raw = Path(meta_path).read_bytes()
        for e in entries:
            descriptor = json.loads(raw[int(offsets[e["row"]]):int(offsets[e["row"] + 1])])
            if descriptor["segments"][e["index"]]["document"]["id"] != e["id"]:
                dropped["misaligned"] += 1
                continue
            item, reason = decode_item(tok, np.asarray(payload[e["row"]]), descriptor, e["index"], e["pool"], banned)
            if item is None:
                dropped[reason] += 1
                continue
            kept[e["pool"], e["lang"], e["mode"]].append((e["rank"], item))
        del payload, raw
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    with (out / "train.jsonl").open("w") as train, (out / "heldout.jsonl").open("w") as held:
        for (pool, lang, mode), rows in sorted(kept.items()):
            rows.sort(key=lambda pair: pair[0])
            items = [item for _, item in rows]
            hold = held_quota(pool, mode)
            for item in items[:hold]:
                held.write(json.dumps(item, ensure_ascii=False) + "\n")
            train_items = items[hold:hold + quota(pool, lang, mode)]
            for item in train_items:
                train.write(json.dumps(item, ensure_ascii=False) + "\n")
            caps = sorted(i["cap"] for i in train_items) or [0]
            summary[f"{pool}/{lang}/{mode}"] = {
                "available": counts.get((pool, lang, mode), 0), "wanted": quota(pool, lang, mode),
                "train": len(train_items), "heldout": min(hold, len(items)), "cap_p50": caps[len(caps) // 2],
                "cap_max": caps[-1]}
    manifest = {"strata": summary, "dropped": dict(dropped),
                "decontamination": {"applied": used, "note": "13-gram overlap with any benchmark test question on disk"},
                "rules": {"target": TARGET, "heldout_per_stratum": HELDOUT, "max_prompt": MAX_PROMPT,
                          "floor": FLOOR, "ceiling": {f"{k[0]}/{k[1]}": v for k, v in CEILING.items()},
                          "default_ceiling": DEFAULT_CEILING}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False), flush=True)


def main():
    if len(sys.argv) not in (4, 5):
        raise SystemExit("usage: rl_select.py SFT_ROOT OUT TOKENIZER [BENCH_ROOT]")
    select(*sys.argv[1:4], sys.argv[4] if len(sys.argv) == 5 else None)


if __name__ == "__main__":
    main()
