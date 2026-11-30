"""Build RL prompt pools from the packed SFT shards.

Reads stage shards, keeps the sources the RL plan can already check, and writes one packed
pool per specialist: train parts, a held-out split, and pack.json. A row is the conversation
up to the last assistant turn, the tools, and the gold check taken from that turn. Teacher
reasoning is not kept.

Pools that need a download or newly written prompts (code tests, knowledge MCQ, Sarvam
episodes, banking, identity, Hinglish, premises) are not built here.

    rl_extract.py /data/spark_cpt/sft_v1 /data/spark_cpt/rl_v1
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sys
import unicodedata

import numpy as np

POOLS = {
    "math": {"en_math2low", "en_math2med", "en_ptmath", "cmath", "math2", "en_math2high"},
    "science": {"en_sci2mcq", "sci2m"},
    "customer": {"en_agent2cs", "agentcs"},
    "tools": {"en_agent4tc", "en_agent4ka", "en_agent2search", "en_toucan", "agentv4", "agentsearch", "ccode"},
    "instructions": {"en_if1", "en_if2on", "en_if2off", "en_if3", "ifchat", "ifv3"},
    "translation": {"bpcc", "pralekha", "en_longtrans"},
}
# updesh rows whose language is English are the into-English translation direction.
TRANSLATION_LANG = {"updesh": {"en"}}
HOLDOUT = {"math": 200, "science": 100, "customer": 100, "tools": 100, "instructions": 200, "translation": 800}
PART = 20000
STAGES = (4096, 8192, 16384, 32768)
ROLE = re.compile(r"<\|(System|User|Tool|Developer|Bot)\|>")
TOOLS = re.compile(r"<tools>(.*?)</tools>", re.S)
EFFORT = re.compile(r"`thinking_effort` guides.*?thinking_effort=(?:low|high)\.\s*", re.S)
END = ("<｜end▁of▁sentence｜>", "<｜end▁of▁text｜>")
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
THOUSANDS = re.compile(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?")
# A gold that names several parts, a condition, an approximation or a range is not one checkable answer.
UNCHECKABLE = re.compile(r"\\q?quad|\\begin\{|\\(?:in|forall|exists|approx|cdots|ldots|dots|mathbb|le|ge|leq|geq|"
                         r"lt|gt|neq|pm|mp|cup|cap|setminus)(?![A-Za-z])|\.\.\.|[<>≤≥≈]|\n")
TEXT_BODY = re.compile(r"\\(?:text|mathrm|textbf|mbox)\s*\{([^{}]*)\}")
INDIC_LETTER = re.compile(r"[\u0900-\u0DFF]")
SPACING = re.compile(r"\\[,;:! ]|\\displaystyle|\\left(?![A-Za-z])|\\right(?![A-Za-z])|\^\{?\\circ\}?|°")
ONE_VARIABLE = re.compile(r"\s*[A-Za-z](?:_\{?\w+\}?)?\s*=\s*([^=]+)")
MAX_MATH_GOLD = 60
LETTER = re.compile(r"(?<![A-Za-z])([A-D])(?![A-Za-z])")
CALL = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
ARG = re.compile(r"<arg_key>(.*?)</arg_key><arg_value>(.*?)</arg_value>", re.S)
WORD = re.compile(r"\w+", re.U)


def pool_of(source, lang):
    for name, sources in POOLS.items():
        if source in sources:
            return name
    if lang in TRANSLATION_LANG.get(source, ()):
        return "translation"
    return None


def clean_system(text):
    text = EFFORT.sub("", text)
    text = TOOLS.sub("", text)
    text = re.sub(r"## Tools\s*You have access to the following functions:\s*", "", text)
    text = text.strip()
    if text.lower() in ("", "you are a helpful assistant."):
        return ""
    return text


def answer_body(body):
    for token in END:
        body = body.replace(token, "")
    body = body.strip()
    if "</think>" in body:
        body = body.split("</think>")[-1].strip()
    return body


def messages_of(text):
    """(prompt messages, answer) from one rendered row. The answer is the last assistant turn."""
    marks = list(ROLE.finditer(text))
    if not marks:
        return None
    turns = []
    for i, mark in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        turns.append((mark.group(1).lower(), text[mark.end():end]))
    bots = [i for i, (role, _) in enumerate(turns) if role == "bot"]
    if not bots:
        return None
    last = bots[-1]
    answer = answer_body(turns[last][1])
    if not answer:
        return None
    messages = []
    for role, body in turns[:last]:
        if role == "bot":
            body = answer_body(body)
            role = "assistant"
        elif role == "system":
            body = clean_system(body)
            if not body:
                continue
        elif role == "developer":
            role = "system"
        body = body.strip()
        if body:
            messages.append({"role": role, "content": body})
    if not any(m["role"] == "user" for m in messages):
        return None
    return messages, answer


def tool_specs(text):
    specs = []
    for block in TOOLS.findall(text):
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    specs.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return specs


def calls_of(text):
    calls = []
    for body in CALL.findall(text):
        head, _, _ = body.partition("<arg_key>")
        name = head.strip()
        if not name:
            continue
        args = {}
        for key, value in ARG.findall(body):
            value = value.strip()
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
            args[key.strip()] = value
        calls.append({"name": name, "arguments": args})
    return calls


def last_boxed(text):
    from spark_cpt.rl_rewards import last_boxed as boxed
    return boxed(text)


def parses(gold):
    """False only when math-verify is installed and cannot read the gold."""
    try:
        from math_verify import parse
    except ImportError:
        return True
    try:
        return bool(parse("$" + gold + "$"))
    except Exception:
        return False


def math_gold(answer):
    """The last boxed answer as one checkable gold, or None. A ``v = x`` answer keeps ``x``; thousands
    separators go from plain numbers; spacing macros, ``\\left``/``\\right`` and degree marks go. Golds
    with several parts, conditions, ranges, approximations, an equation or words (two or more in a
    ``\\text`` block, or any Indic letters) are dropped, as is an answer with no box (the last number of
    a free-form answer is not reliably the answer)."""
    box = last_boxed(answer)
    if box is None:
        return None
    box = "".join(str(unicodedata.digit(c)) if not c.isascii() and unicodedata.category(c) == "Nd" else c
                  for c in box)
    gold = SPACING.sub(" ", box).strip().strip("$").strip()
    if not gold or UNCHECKABLE.search(gold):
        return None
    if INDIC_LETTER.search(gold) or any(sum(any(c.isalpha() for c in word) for word in body.split()) >= 2
                                        for body in TEXT_BODY.findall(gold)):
        return None
    if "=" in gold:
        one = ONE_VARIABLE.fullmatch(gold)
        if one is None:
            return None
        gold = one.group(1).strip()
    if THOUSANDS.fullmatch(gold):
        gold = gold.replace(",", "")
    gold = " ".join(gold.split())
    if len(gold) > MAX_MATH_GOLD or not parses(gold):
        return None
    return gold


def gold_for(pool, answer):
    if pool == "math":
        gold = math_gold(answer)
        return ("math", gold) if gold else (None, None)
    if pool == "science":
        boxed = last_boxed(answer)
        if boxed is not None and boxed.strip().upper() in ("A", "B", "C", "D"):
            return "letter", boxed.strip().upper()
        letters = LETTER.findall(answer)
        return ("letter", letters[-1]) if letters else (None, None)
    if pool in ("customer", "tools"):
        calls = calls_of(answer)
        if calls:
            return "tool_calls", calls
        return "reference", answer
    if pool == "instructions":
        return "reference", answer
    if pool == "translation":
        return "chrf", answer
    return None, None


def grams(text, n=13):
    words = WORD.findall(text.lower())
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def banned_grams(indic_root):
    """13-grams of GSM8K and the Indic GSM8K questions that are on disk."""
    import pyarrow.parquet as pq
    banned = set()
    root = Path(indic_root)
    if not root.exists():
        return banned, []
    used = []
    for path in sorted(root.glob("*/test/*.parquet")):
        names = set(pq.read_schema(path).names)
        cols = [c for c in ("question", "original_question") if c in names]
        if "question" not in cols:
            continue
        for row in pq.read_table(path, columns=cols).to_pylist():
            for key in cols:
                if row.get(key):
                    banned |= grams(row[key])
        used.append(path.parent.parent.name)
    return banned, sorted(set(used))


def hold_ids(ids, count):
    ranked = sorted(ids, key=lambda item: hashlib.sha256(item.encode()).digest())
    return set(ranked[:min(count, len(ranked))])


def extract(sft_root, out_root, tokenizer_path, indic_root):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tokenizer_path)
    banned, used = banned_grams(indic_root)
    out = Path(out_root)
    out.mkdir(parents=True, exist_ok=True)
    sinks, counts, dropped = {}, {}, {"no_gold": 0, "contaminated": 0, "no_split": 0}
    seen = set()

    def sink(pool):
        if pool not in sinks:
            path = out / pool
            path.mkdir(parents=True, exist_ok=True)
            sinks[pool] = (path / "all.jsonl").open("w")
            counts[pool] = {"rows": 0, "sources": {}, "langs": {}}
        return sinks[pool]

    for cap in STAGES:
        shard_dir = Path(sft_root) / f"stage-{cap}" / "shards"
        parts = sorted(shard_dir.glob("part-*.uint16"))
        print(f"stage {cap}: {len(parts)} shards", flush=True)
        for payload_path in parts:
            stem = payload_path.name[:-len(".uint16")]
            payload = np.memmap(payload_path, dtype="<u2", mode="r").reshape(-1, cap)
            meta = np.memmap(shard_dir / f"{stem}.segments.jsonl", dtype=np.uint8, mode="r")
            offsets = np.memmap(shard_dir / f"{stem}.offsets.uint64", dtype="<u8", mode="r")
            for number in range(len(payload)):
                descriptor = json.loads(meta[int(offsets[number]):int(offsets[number + 1])].tobytes())
                row = payload[number]
                for seg in descriptor["segments"]:
                    doc = seg["document"]
                    pool = pool_of(doc["source"], doc["lang"])
                    if pool is None or doc["id"] in seen:
                        continue
                    seen.add(doc["id"])
                    text = tok.decode(row[seg["start"]:seg["end"]].tolist())
                    parsed = messages_of(text)
                    if parsed is None:
                        dropped["no_split"] += 1
                        continue
                    messages, answer = parsed
                    check, gold = gold_for(pool, answer)
                    if check is None:
                        dropped["no_gold"] += 1
                        continue
                    user = " ".join(m["content"] for m in messages if m["role"] == "user")
                    if grams(user) & banned:
                        dropped["contaminated"] += 1
                        continue
                    record = {"id": doc["id"], "pool": pool, "lang": doc["lang"], "source": doc["source"],
                              "mode": doc["mode"], "messages": messages, "answer": answer,
                              "check": check, "gold": gold}
                    specs = tool_specs(text)
                    if specs:
                        record["tools"] = specs
                    sink(pool).write(json.dumps(record, ensure_ascii=False) + "\n")
                    stat = counts[pool]
                    stat["rows"] += 1
                    stat["sources"][doc["source"]] = stat["sources"].get(doc["source"], 0) + 1
                    stat["langs"][doc["lang"]] = stat["langs"].get(doc["lang"], 0) + 1
            del payload, meta, offsets
            print(json.dumps({"stage": cap, "shard": stem, "kept": {p: c["rows"] for p, c in counts.items()},
                              "dropped": dropped}, ensure_ascii=False), flush=True)
    for handle in sinks.values():
        handle.close()
    manifest = {"decontamination": {"applied": ["gsm8k", "gsm8k-indic"], "files": used,
                                    "missing": ["MATH-500", "AIME", "GPQA", "HumanEval", "MBPP",
                                                "LiveCodeBench", "MILU", "MMLU-Indic", "ARC-Indic",
                                                "Belebele", "IFBench", "BFCL", "tau2"]},
                "dropped": dropped, "not_built": [
                    "code (no hidden tests on disk)",
                    "indic knowledge (indic-squad, TriviaQA, Nemotron-RL MCQ)",
                    "customer episodes and banking",
                    "text-to-SQL, schema-only rows, irrelevance",
                    "identity, Hinglish, Tanglish, indic format templates, false premises"]}
    for pool, stat in counts.items():
        manifest[pool] = pack(out / pool, stat, HOLDOUT[pool])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(json.dumps(manifest, indent=1, ensure_ascii=False), flush=True)


def pack(pool_dir, stat, hold_count):
    """Split all.jsonl into a held-out file and train parts of PART rows. The held-out ids are the
    first ``hold_count`` in sha256 order."""
    path = pool_dir / "all.jsonl"
    ids = []
    with path.open() as handle:
        for line in handle:
            ids.append(json.loads(line)["id"])
    held = hold_ids(ids, hold_count)
    train_path, held_path, part_n, in_part = None, (pool_dir / "heldout.jsonl").open("w"), 0, 0
    parts, train_rows, held_rows = [], 0, 0
    with path.open() as handle:
        for line in handle:
            if json.loads(line)["id"] in held:
                held_path.write(line)
                held_rows += 1
                continue
            if train_path is None or in_part >= PART:
                if train_path:
                    train_path.close()
                name = f"part-{part_n:05d}.jsonl"
                parts.append(name)
                train_path = (pool_dir / name).open("w")
                part_n += 1
                in_part = 0
            train_path.write(line)
            in_part += 1
            train_rows += 1
    if train_path:
        train_path.close()
    held_path.close()
    os.remove(path)
    info = {"rows": stat["rows"], "train": train_rows, "heldout": held_rows, "parts": parts,
            "sources": stat["sources"], "langs": stat["langs"]}
    (pool_dir / "pack.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    return info


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: rl_extract.py SFT_ROOT OUT TOKENIZER")
    extract(sys.argv[1], sys.argv[2], sys.argv[3],
            "/data/spark_cpt/bench_indic/sarvamai/gsm8k-indic")


if __name__ == "__main__":
    main()
