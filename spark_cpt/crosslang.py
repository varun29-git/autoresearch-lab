"""Cross-lingual thinking rows from translations that still carry the English source.

  crosslang.py FILES... --out OUT.jsonl [--per-lang 1200]

Each Bodhan row stores the original English prompt (``source_content``) and the English
reasoning (``think``) next to the translated answer. This keeps the English prompt and
reasoning, and adds one short request ("Answer in Tamil.") so the renderer opens the
reasoning with "The user asked in English, but requested the answer in Tamil." Half the
rows (by id) put that request on the user turn; half put it on the system turn.

A row is skipped when the English prompt already names a language, any turn is a tool
call, the reasoning tells the model to answer in English, or the translation is missing.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
from collections import Counter
from pathlib import Path

from spark_cpt.target_language import NAMES, SCRIPT_OF, explicit_target, script_counts, target_language

LANGS = ("hi", "bn", "ta", "te", "kn", "mr", "gu")
PHRASES = ("Answer in {name}.", "Reply in {name} only.", "Write the answer in {name}.",
           "Please respond in {name}.")
COMMITS_ENGLISH = re.compile(
    r"\b(?:my response has to be in English|the language is English)\b"
    r"|\b(?:answer|respond|reply|write|response|output)\w*\b[^.?\n]{0,40}\bin English\b", re.I)


def phrase(record_id, lang):
    n = int(hashlib.sha256(f"phrase/{record_id}".encode()).hexdigest()[:8], 16)
    return PHRASES[n % len(PHRASES)].format(name=NAMES[lang])


def on_system(record_id):
    return int(hashlib.sha256(f"where/{record_id}".encode()).hexdigest()[:8], 16) % 2 == 0


def in_target_script(text, lang):
    counts = script_counts(text)
    total = sum(counts.values())
    if total < 8:
        return counts[SCRIPT_OF[lang]] > 0
    return counts[SCRIPT_OF[lang]] / total >= 0.6


def convert(record):
    """One sft_render record, or None when the row cannot teach the cross-lingual line."""
    lang = record.get("lang")
    if lang not in LANGS or not record.get("id"):
        return None
    turns = record.get("turns")
    if not isinstance(turns, list) or record.get("tools"):
        return None
    if any(t.get("role") not in ("system", "user", "assistant") or t.get("tool_calls") for t in turns):
        return None
    users = [t for t in turns if t["role"] == "user"]
    if not users or any(not (t.get("source_content") or "").strip() for t in users):
        return None
    if any(explicit_target(t.get("source_content") or "") for t in users):
        return None
    if any(explicit_target(t.get("content") or "") for t in turns if t["role"] == "system"):
        return None
    request = phrase(record["id"], lang)
    as_system = on_system(record["id"])
    out, reasoned, request_placed = [], False, False
    if as_system and not any(t["role"] == "system" for t in turns):
        out.append({"role": "system", "content": request})
        request_placed = True
    for t in turns:
        if t["role"] == "system":
            content = (t.get("content") or "").strip()
            if as_system and not request_placed:
                content = (content + "\n\n" + request).strip()
                request_placed = True
            if content:
                out.append({"role": "system", "content": content})
            continue
        if t["role"] == "user":
            content = t["source_content"].strip()
            if not as_system and t is users[-1]:
                content += "\n\n" + request
            out.append({"role": "user", "content": content})
            continue
        content = (t.get("content") or "").strip()
        think = (t.get("think") or t.get("reasoning_content") or "").strip()
        if not content or content == (t.get("source_content") or "").strip() or not in_target_script(content, lang):
            return None
        turn = {"role": "assistant", "content": content}
        if think:
            if COMMITS_ENGLISH.search(think):
                return None
            turn["think"] = think
            reasoned = True
        out.append(turn)
    if not reasoned or target_language(out, lang) != ("en", lang):
        return None
    return {"id": f"xlang/{record['id']}", "lang": lang, "source": "xlang", "turns": out}


def gather(paths, per_lang):
    heaps = {lang: [] for lang in LANGS}
    stats = Counter()
    seen = 0
    for path in paths:
        for line in open(path):
            if not line.strip():
                continue
            record = json.loads(line)
            stats[f"seen:{record.get('lang', '?')}"] += 1
            made = convert(record)
            if made is None:
                stats["drop"] += 1
                continue
            rank = int(hashlib.sha256(made["id"].encode()).hexdigest()[:8], 16)
            heap = heaps[made["lang"]]
            heapq.heappush(heap, (-rank, seen, made))
            seen += 1
            if len(heap) > per_lang:
                heapq.heappop(heap)
            stats[f"pass:{made['lang']}"] += 1
    kept = [item for heap in heaps.values() for item in heap]
    kept.sort(key=lambda item: item[2]["id"])
    return [item[2] for item in kept], stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--per-lang", type=int, default=1200)
    args = parser.parse_args()
    records, stats = gather(args.inputs, args.per_lang)
    with open(args.out, "w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    stats["kept"] = len(records)
    print(json.dumps(dict(sorted(stats.items())), indent=1))


if __name__ == "__main__":
    main()
