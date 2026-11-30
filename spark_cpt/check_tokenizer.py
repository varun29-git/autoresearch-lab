"""Validate the grafted tokenizer against stock Spark and Sarvam-1 on held-out text.

Checks: exact round trip, special tokens, vocabulary size and reachability,
English/code/math cost relative to stock Spark, and Indic fertility.
"""
from __future__ import annotations

import argparse
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from tokenizers import Tokenizer

from spark_cpt.graft_tokenizer import raw_bytes, surface_of


def words(text):
    return max(1, len(text.split()))


def script_class(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "other"
    native = sum(1 for c in letters if 0x0900 <= ord(c) <= 0x0CFF)
    return "native" if native >= 0.5 * len(letters) else "latin"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--spark", required=True)
    parser.add_argument("--sarvam", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--train-sample")
    parser.add_argument("--reach-chars", type=int, default=60_000_000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    new = Tokenizer.from_file(args.tokenizer)
    spark = Tokenizer.from_file(args.spark)
    sarvam = Tokenizer.from_file(args.sarvam)
    spec = json.loads(Path(args.tokenizer).read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    report = {"vocab_size": new.get_vocab_size(), "model_vocab": len(vocab)}

    rows = [json.loads(line) for line in open(args.heldout, encoding="utf-8")]
    failures = []
    per = defaultdict(lambda: Counter())
    identical = Counter()
    for row in rows:
        text = unicodedata.normalize("NFC", row["text"])
        ids = new.encode(text, add_special_tokens=False).ids
        if new.decode(ids, skip_special_tokens=False) != text:
            failures.append(row["language"])
        lang = row["language"] if row["language"] == "en" else f"{row['language']}/{script_class(text)}"
        stock = spark.encode(text, add_special_tokens=False)
        bucket = per[lang]
        bucket["docs"] += 1
        bucket["words"] += words(text)
        bucket["bytes"] += len(text.encode("utf-8"))
        bucket["new"] += len(ids)
        bucket["spark"] += len(stock.ids)
        bucket["sarvam"] += len(sarvam.encode(text, add_special_tokens=False).ids)
        if lang == "en":
            identical["docs"] += 1
            identical["same"] += new.encode(text, add_special_tokens=False).tokens == stock.tokens
    report["round_trip_failures"] = len(failures)
    report["round_trip_failures_by_language"] = dict(Counter(failures))
    report["heldout"] = {
        lang: {
            "docs": c["docs"],
            "new_tokens_per_word": round(c["new"] / c["words"], 4),
            "spark_tokens_per_word": round(c["spark"] / c["words"], 4),
            "sarvam_tokens_per_word": round(c["sarvam"] / c["words"], 4),
            "new_vs_spark": round(c["new"] / c["spark"], 4),
            "new_vs_sarvam": round(c["new"] / c["sarvam"], 4),
            "new_bytes_per_token": round(c["bytes"] / c["new"], 3),
        }
        for lang, c in sorted(per.items())
    }
    report["english_docs_identical_to_spark"] = round(identical["same"] / max(1, identical["docs"]), 4)

    specials = {}
    for item in spec["added_tokens"]:
        got = new.encode(f"x{item['content']}y", add_special_tokens=False).ids
        specials[item["content"]] = item["id"] in got
    report["added_tokens"] = len(spec["added_tokens"])
    report["added_tokens_single_id"] = sum(specials.values())
    chat = "<|User|>नमस्ते, how are you?<|Bot|><think>\n</think>ठीक हूँ।<tool_call>{\"a\":1}</tool_call>"
    chat_ids = new.encode(chat, add_special_tokens=False).ids
    report["chat_round_trip"] = new.decode(chat_ids, skip_special_tokens=False) == chat

    if args.train_sample:
        emitted = Counter()
        used = 0
        batch = []
        lines = open(args.train_sample, encoding="utf-8").readlines()
        total = sum(len(line) for line in lines)
        stride = max(1, round(total / args.reach_chars))
        for line in lines[::stride]:
            text = unicodedata.normalize("NFC", json.loads(line)["text"])
            batch.append(text)
            used += len(text)
            if len(batch) == 512:
                for enc in new.encode_batch(batch, add_special_tokens=False):
                    emitted.update(enc.ids)
                batch = []
        del lines
        for enc in new.encode_batch(batch, add_special_tokens=False):
            emitted.update(enc.ids)
        added_ids = {item["id"] for item in spec["added_tokens"]}
        token_of = {index: token for token, index in vocab.items()}
        parents = defaultdict(list)
        for pair in spec["model"]["merges"]:
            left, right = pair if not isinstance(pair, str) else pair.split(" ")
            parents[left + right].extend((left, right))
        needed = set()
        stack = [token_of[i] for i in emitted]
        while stack:
            token = stack.pop()
            if token in needed:
                continue
            needed.add(token)
            stack.extend(parents.get(token, ()))
        dead = [token for token, index in vocab.items() if token not in needed and index not in added_ids]
        dead_kinds = Counter("byte" if len(t) == 1 else "fragment" if surface_of(t) is None else
                             "indic" if 0xE0 in raw_bytes(t) else "other" for t in dead)
        report["dead_tokens"] = len(dead)
        report["dead_tokens_by_kind"] = dict(dead_kinds)
        report["dead_examples"] = [surface_of(t) or t for t in dead if len(t) > 1][:40]
        Path(args.output).with_name("dead.json").write_text(
            json.dumps(sorted(t for t in dead if len(t) > 1), ensure_ascii=False), encoding="utf-8")
        never = [token for token, index in vocab.items() if index not in emitted and index not in added_ids]
        kinds = Counter()
        for token in never:
            surface = surface_of(token)
            if len(token) == 1:
                kinds["byte"] += 1
            elif surface is None:
                kinds["fragment"] += 1
            elif 0xE0 in raw_bytes(token):
                kinds["indic"] += 1
            else:
                kinds["other"] += 1
        report["reach_sample_chars"] = used
        report["never_emitted"] = len(never)
        report["never_emitted_by_kind"] = dict(kinds)
        report["never_emitted_examples"] = [surface_of(t) or t for t in never[:40]]
    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
