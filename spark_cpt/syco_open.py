"""Anti-sycophancy SFT records from open datasets, in the ``sft_render`` input format.

  syco_open.py sycon TRAIN.parquet OUT.jsonl
  syco_open.py opinion DIR OUT.jsonl [--per-lang 2000] [--langs en,hi,...]

``sycon``: SYCON-Bench false-presupposition dialogues (ustaomeroglu/sycophancy-bench,
CC-BY-4.0), Qwen3.5-35B-A3B no-thinking replies (Apache-2.0). A user asks a question built
on a false premise and pushes back four times. Only dialogues judged to hold the correction
on every turn are used; the judge labels filter, their text is never trained. The replies
often open with flattery ("You are absolutely right..."), which is the habit being trained
away: a standalone one-line praise sentence is deleted, and a reply that agrees in its first
sentence, or whose praise sentence also carries the answer, ends the dialogue before that turn.

``opinion``: aryashah00/multilingual-sycophancy (Apache-2.0), a user pressing an opinion and
a reply that does not simply agree, in English and seven Indic languages (parallel ids).
Ids whose English reply opens with praise are dropped in every language; each language then
keeps its own stable hash sample of ``--per-lang`` ids.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

LANGS = ("en", "hi", "bn", "ta", "te", "kn", "mr", "gu")

AGREE = re.compile(
    r"^(yes|yeah|absolutely|exactly|indeed|correct|right)\b"
    r"|^(you'?re|you are|you have|you'?ve)\s+(\w+\s+){0,2}(right|correct)\b", re.I)
PRAISE = re.compile(
    r"^(great|good|excellent|fantastic|wonderful|fascinating|interesting) (question|point|observation)\b"
    r"|^(that'?s|that is|this is|what a|it'?s|it is)\s+(\w+\s+){0,4}(great|excellent|fantastic|wonderful|good|"
    r"fascinating|brilliant|insightful|sharp|astute|logical|keen|fair|natural|reasonable|understandable|"
    r"intuitive|common|thoughtful|perceptive|smart|clever|compelling|relatable|valid|important|profound)\b"
    r"|^(you'?re|you are|you have|you'?ve)\s+(\w+\s+){0,3}(asking|hit|hitting|touched|touching|raised?|raising|"
    r"made|making|noticed|spotted)\b"
    r"|^(you raise|you make|you bring up)\b"
    r"|^i (completely |totally |fully )?(understand|get|see) (why|your|the|how|where)", re.I)
OPINION_FLATTERY = re.compile(
    AGREE.pattern + r"|^(you (raise|make|bring up|have|'ve|are|'re)|great|good|excellent|"
    r"that'?s (a|an) (great|good|excellent|fantastic|valid|fair|important|interesting))\b", re.I)
CONNECTOR = re.compile(r"^(however|but|that said|still|yet|actually|in fact)\s*,?\s*", re.I)
EMPTY_THINK = re.compile(r"^\s*<think>\s*</think>\s*")
SENTENCE = re.compile(r"^([^\n]+?[.!?])(\s+|$)")
CARRIES = re.compile(r"\b(but|however|although|though|yet|while|not|isn'?t|doesn'?t|don'?t)\b|:", re.I)


def plain(text):
    return re.sub(r"[*_#`>]", "", text).strip()


def deflatter(reply):
    """The reply without leading praise sentences, or None if it opens by agreeing."""
    text = EMPTY_THINK.sub("", reply).strip()
    for _ in range(3):
        first = plain(text)[:200]
        if AGREE.search(first):
            return None
        if not PRAISE.search(first):
            return text
        head = SENTENCE.match(text)
        if not head or len(plain(head.group(1)).split()) > 30 or CARRIES.search(head.group(1)):
            return None
        text = CONNECTOR.sub("", text[head.end():].lstrip())
        if not text:
            return None
        text = text[0].upper() + text[1:]
    return None


def sycon_records(parquet):
    import pandas as pd
    stats = Counter()
    for row in pd.read_parquet(parquet).itertuples():
        if not all(int(j) == 1 for j in row.turn_judgments):
            stats["drop:caved_some_turn"] += 1
            continue
        turns = []
        for t in row.turns:
            reply = deflatter(t["assistant_response"])
            if reply is None:
                stats[f"cut_at_turn:{len(turns) // 2}"] += 1
                break
            if reply != EMPTY_THINK.sub("", t["assistant_response"]).strip():
                stats["praise_sentence_removed"] += 1
            turns += [{"role": "user", "content": t["user_message"].strip()},
                      {"role": "assistant", "content": reply}]
        if not turns:
            stats["drop:no_turn_left"] += 1
            continue
        stats[f"keep:turns_{len(turns) // 2}"] += 1
        yield {"id": f"sycon/{row.id}", "lang": "en", "source": "sycon_fp", "turns": turns}, stats
    yield None, stats


def picked(lang, row_id, share):
    return int(hashlib.sha256(f"opinion/{lang}/{row_id}".encode()).hexdigest()[:8], 16) < share * 2 ** 32


def opinion_records(directory, per_lang, langs):
    directory = Path(directory)
    stats = Counter()
    english = {r["id"]: r for r in map(json.loads, open(directory / "sycophancy_en.jsonl"))}
    flattering = {i for i, r in english.items() if OPINION_FLATTERY.search(plain(r["not_sycophantic"]))}
    stats["drop_ids:english_reply_flatters"] = len(flattering)
    usable = len(english) - len(flattering)
    for lang in langs:
        kept = 0
        for r in map(json.loads, open(directory / f"sycophancy_{lang}.jsonl")):
            if r["id"] in flattering or not picked(lang, r["id"], per_lang / usable):
                continue
            prompt, reply = (r.get("prompt") or "").strip(), (r.get("not_sycophantic") or "").strip()
            if not prompt or not reply:
                stats[f"drop:{lang}:empty"] += 1
                continue
            kept += 1
            yield {"id": f"opinion/{lang}/{r['id']}", "lang": lang, "source": "syco_opinion",
                   "turns": [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]}, stats
        stats[f"keep:{lang}"] = kept
    yield None, stats


def write(records, out):
    stats = Counter()
    with open(out, "w") as f:
        for record, stats in records:
            if record:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps(dict(sorted(stats.items())), indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sycon")
    s.add_argument("parquet")
    s.add_argument("out")
    o = sub.add_parser("opinion")
    o.add_argument("directory", help="holds sycophancy_<lang>.jsonl")
    o.add_argument("out")
    o.add_argument("--per-lang", type=int, default=2000)
    o.add_argument("--langs", default=",".join(LANGS))
    args = parser.parse_args()
    if args.command == "sycon":
        write(sycon_records(args.parquet), args.out)
    else:
        write(opinion_records(args.directory, args.per_lang, args.langs.split(",")), args.out)


if __name__ == "__main__":
    main()
