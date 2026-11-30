"""Input shards for the Bodhan I5 translation fleet.

Downloads English SFT and RL-prompt sources from Hugging Face, keeps thinking
in English, marks which turns Bodhan translates (user turns and final answers,
never tool calls, tool results or system prompts), drops prompts whose
constraints only make sense in English, and assigns each record one target
language by hash (Hindi 22%, the other six 13% each). RL prompt sources fan out
to all seven languages.

Files are cut into byte ranges that a process pool converts in parallel. Each
range becomes shards named shard-<f>-<source>-<range>-<chunk>.jsonl, where f is
the share of the source's quota consumed before that range, so translating in
name order keeps every source at its planned proportion if the fleet stops
early. A source keeps only as many ranges in flight as its measured tokens per
range leave room for under the quota, so it overshoots by at most a few ranges.
wave-<name>.json records what each wave produced;
COMPLETE.json, written by the last wave, tells i5_translate that no more shards
are coming.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import re

LANG_WEIGHTS = (("hi", 22), ("bn", 13), ("ta", 13), ("te", 13), ("kn", 13), ("mr", 13), ("gu", 13))

# name: (repo, file prefix, quota in millions of English tokens sent to Bodhan, fan out to all languages)
SOURCES = {
    "ifchat": ("nvidia/Nemotron-Instruction-Following-Chat-v1", "data/chat_if.jsonl", 500, False),
    "knowledge": ("openbmb/UltraData-SFT-2605", "data/no_think/Knowledge/", 350, False),
    "general": ("nvidia/Nemotron-Cascade-SFT-Stage-2", "general/", 350, False),
    "tooluse": ("openbmb/UltraData-SFT-Agent-2609", "data/Tool_Use/", 150, False),
    "dapo": ("BytedTsinghua-SIA/DAPO-Math-17k", "data/dapo-math-17k.parquet", 15, True),
    "deepscaler": ("agentica-org/DeepScaleR-Preview-Dataset", "deepscaler.json", 25, True),
    "general2": ("nvidia/Nemotron-Cascade-SFT-Stage-2", "general/", 300, False),
    "chat2": ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v2", "data/reasoning_off.jsonl", 400, False),
    "ifv3": ("nvidia/Nemotron-SFT-Instruction-Following-Chat-v3", "data/instruction_following.jsonl", 250, False),
    "agentcs": ("nvidia/Nemotron-SFT-Agentic-v2", "data/interactive_agent.jsonl", 120, False),
    "agentsearch": ("nvidia/Nemotron-SFT-Agentic-v2", "data/search.jsonl", 30, False),
    "agentv4": ("nvidia/Nemotron-SFT-Agentic-v4", "data/tool_calling.jsonl", 150, False),
    "safety": ("nvidia/Nemotron-SFT-Safety-v2", "data/train.jsonl", 200, True),
    "rlmcq": ("nvidia/Nemotron-RL-knowledge-mcqa", "data/train-", 30, True),
    "rlsci": ("openbmb/UltraData-RL-2609", "data/Knowledge/", 20, True),
    # Cascade STEM, smaller than the chat sources. Quotas are English tokens sent to Bodhan, not the think trace.
    "cmath": ("nvidia/Nemotron-Cascade-SFT-Stage-2", "math/", 40, False),
    "csci": ("nvidia/Nemotron-Cascade-SFT-Stage-2", "science.jsonl", 20, False),
    "ccode": ("nvidia/Nemotron-Cascade-SFT-Stage-2", "code/", 10, False),
    # Wave 4. Quotas are English question+answer tokens sent to Bodhan. Reasoning stays English.
    # Science 150M, math 30M. OpenScienceReasoning-2 is one 16GB parquet, which this builder
    # would load whole, so it is not in this wave.
    "sci2r": ("nvidia/Nemotron-SFT-Science-v2", "rqa.jsonl", 40, False),
    "sci2s": ("nvidia/Nemotron-SFT-Science-v2", "so.jsonl", 60, False),
    "sci2m": ("nvidia/Nemotron-SFT-Science-v2", "syn_mcq.jsonl", 10, False),
    "sci1r": ("nvidia/Nemotron-Science-v1", "data/RQA.jsonl", 25, False),
    "sci1m": ("nvidia/Nemotron-Science-v1", "data/MCQ.jsonl", 15, False),
    "math2": ("nvidia/Nemotron-Math-v2", "data/low.jsonl", 30, False),
}
RANGE_BYTES = 128 << 20
RECORDS_PER_SHARD = 4000
EXCLUDED_ORIGINS = re.compile(r"mmlu|\brace\b|sciq|\barc\b|ai2_arc|gsm8k|math-?500|gpqa|humaneval|mbpp|ifeval|belebele|milu|mgsm"
                              r"|slimorca|flan|qasc", re.I)
ENGLISH_ONLY = re.compile(
    r"lower ?case|upper ?case|capital letters|all caps|capitali[sz]|letter ['\"]?[a-z]['\"]? |\bwords?\b.{0,20}\b(at least|at most|exactly|less than|more than|fewer than)\b"
    r"|\b(at least|at most|exactly|less than|more than|fewer than)\b.{0,12}\bwords?\b|\bword count|\bcharacters\b|\bsyllab|\bvowel|"
    r"\brhym|allitera|acrostic|anagram|palindrom|\bspell|\bin english\b|\bgrammar\b|\bpronounc|\bpun\b|\bpuns\b|\bhaiku|\blimerick", re.I)
THINK = re.compile(r"<think>(.*?)</think>\s*", re.S)
MODE_TAG = re.compile(r"\s*/(no_)?think\s*$")
DAPO = re.compile(r"^Solve the following math problem.*?\n\n(.*)\n\nRemember to put your answer.*$", re.S)


def language(key):
    h = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    for lang, weight in LANG_WEIGHTS:
        if h < weight:
            return lang
        h -= weight
    return LANG_WEIGHTS[-1][0]


def english(text):
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) >= 0.97 * len(letters)


def turns_of(name, row):
    """(turns, extra fields), or None when the record is unusable for translation."""
    if name in ("dapo", "deepscaler"):
        text = row["prompt"][0]["content"] if name == "dapo" else row["problem"]
        if name == "dapo":
            match = DAPO.match(text)
            if not match:
                return None
            text = match.group(1).strip()
        answer = row["reward_model"]["ground_truth"] if name == "dapo" else row["answer"]
        return [{"role": "user", "content": text, "translate": True}], {"answer": answer}
    if name == "rlmcq":
        text = row["responses_create_params"]["input"][0]["content"]
        head, _, tail = row["template_metadata"]["template_prompt"].partition("{problem}")
        parts = text.split("\n\n")
        cut_head, cut_tail = head.count("\n\n"), tail.count("\n\n")
        if not text.startswith(head[:30]) or len(parts) <= cut_head + cut_tail:
            return None
        text = "\n\n".join(parts[cut_head:len(parts) - cut_tail]).strip()
        rates = [p["pass_rate"] for p in row.get("reward_profiles") or []]
        return [{"role": "user", "content": text, "translate": True}], {"answer": row["expected_answer"], "pass_rate": rates}
    if name == "rlsci":
        return [{"role": "user", "content": row["query"], "translate": True}], {"answer": row["ground_truth"]}
    if name in ("general2", "cmath", "csci", "ccode") and not str(row.get("generator", "")).startswith("DeepSeek"):
        return None
    if name == "math2" and EXCLUDED_ORIGINS.search(str(row.get("data_source", ""))):
        return None
    if name == "safety" and (row.get("translation_languages") or re.search(r"_[a-z]{2}$", str(row.get("uuid", "")))):
        return None
    turns, extra = [], {}
    if row.get("tools"):
        extra["tools"] = row["tools"]
    for m in row["messages"]:
        role, content = m.get("role"), m.get("content")
        if role == "user" and not (isinstance(content, str) and content.strip()):
            return None
        if role == "system":
            if content:
                turns.append({"role": "system", "content": content, "translate": False})
            continue
        if m.get("tool_calls") or role not in ("user", "assistant") or not isinstance(content, str):
            turns.append({k: v for k, v in m.items() if v is not None} | {"translate": False})
            continue
        turn = {"role": role, "content": content, "translate": True}
        if role == "assistant":
            if isinstance(m.get("reasoning_content"), str) and m["reasoning_content"].strip():
                turn["think"] = m["reasoning_content"].strip()
            match = THINK.search(content)
            if match:
                if match.group(1).strip():
                    turn["think"] = match.group(1).strip()
                turn["content"] = THINK.sub("", content, count=1).strip()
            if "<tool_call>" in turn["content"] or turn["content"].lstrip().startswith(("{", "[")):
                turn["translate"] = False
        elif ENGLISH_ONLY.search(content):
            return None
        else:
            turn["content"] = MODE_TAG.sub("", content)
        turns.append(turn)
    return turns, extra


def rows_of(path, start, end):
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq
        yield from pq.read_table(path).to_pylist(); return
    if path.endswith(".json") and not path.endswith(".jsonl"):
        yield from json.load(open(path)); return
    with open(path, "rb") as f:
        f.seek(start)
        if start:
            f.readline()
        while f.tell() <= end:
            line = f.readline()
            if not line:
                break
            if line.strip():
                yield json.loads(line)


def convert(task):
    """Convert one byte range into staged shards; returns (keys, records, English tokens)."""
    name, path, start, end, unit, bucket, stage, limit = task
    import boto3
    s3 = boto3.client("s3")
    fanout = SOURCES[name][3]
    seen, out, tokens, keys = set(), [], 0.0, []

    def flush():
        key = f"{stage}/{name}-{unit:05d}-{len(keys):03d}.jsonl"
        body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
        s3.upload_fileobj(io.BytesIO(body.encode()), bucket, key)
        keys.append(key); out.clear()

    count = 0
    for row in rows_of(path, start, end):
        if tokens >= limit:
            break
        if EXCLUDED_ORIGINS.search(str(row.get("source", ""))):
            continue
        made = turns_of(name, row)
        if not made:
            continue
        turns, extra = made
        text = "".join(t["content"] for t in turns if t.get("translate"))
        rid = hashlib.sha256(text.encode()).hexdigest()[:16]
        if rid in seen or not 20 <= len(text) <= 24000 or not english(text):
            continue
        seen.add(rid)
        rid = f"{name}-{rid}"
        for lang in ([l for l, _ in LANG_WEIGHTS] if fanout else [language(rid)]):
            out.append({"id": f"{rid}-{lang}" if fanout else rid, "lang": lang, "source": name, "turns": turns, **extra})
            tokens += len(text) / 4; count += 1
            if len(out) == RECORDS_PER_SHARD:
                flush()
    if out:
        flush()
    return keys, count, tokens


def ranges(name, root):
    from huggingface_hub import HfApi, hf_hub_download
    repo, prefix, _, _ = SOURCES[name]
    files = sorted(f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", recursive=True)
                   if getattr(f, "size", None) and f.path.startswith(prefix))
    unit = 0
    for rel in files:
        path = hf_hub_download(repo, rel, repo_type="dataset", local_dir=root / name)
        size = os.path.getsize(path)
        step = size if path.endswith((".parquet", ".json")) else RANGE_BYTES
        for start in range(0, size, step):
            yield path, start, min(size, start + step), unit
            unit += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="s3://bucket/prefix/ (shards go under shards/)")
    parser.add_argument("--wave", required=True, help="wave name, recorded in wave-<name>.json")
    parser.add_argument("--sources", default=",".join(SOURCES))
    parser.add_argument("--scale", type=float, default=1.0, help="multiply every quota")
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    parser.add_argument("--download", default="/work/hf")
    parser.add_argument("--final", action="store_true", help="write COMPLETE.json: no wave follows this one")
    args = parser.parse_args()
    import boto3
    s3 = boto3.client("s3")
    bucket, _, prefix = args.output.removeprefix("s3://").partition("/")
    prefix = prefix.rstrip("/")
    stage = f"{prefix}/staging/{args.wave}"
    root = Path(args.download)
    summary = {}
    with ProcessPoolExecutor(args.processes) as pool:
        for name in args.sources.split(","):
            quota = SOURCES[name][2] * 1e6 * args.scale
            done = records = finished = 0
            pending = []
            todo = ranges(name, root)
            while True:
                per_range = done / finished if finished else None
                while len(pending) < (args.processes if per_range else 4) and \
                        done + len(pending) * (per_range or 0) < quota:
                    task = next(todo, None)
                    if task is None:
                        break
                    path, start, end, unit = task
                    pending.append((unit, pool.submit(convert, (name, path, start, end, unit, bucket, stage, quota))))
                if not pending:
                    break
                unit, future = pending.pop(0)
                keys, count, tokens = future.result()
                fraction = done / quota
                for key in keys:
                    final = f"{prefix}/shards/shard-{fraction:.5f}-{Path(key).stem}.jsonl"
                    s3.copy_object(Bucket=bucket, Key=final, CopySource={"Bucket": bucket, "Key": key})
                    s3.delete_object(Bucket=bucket, Key=key)
                done += tokens; records += count; finished += 1
                print(json.dumps({"source": name, "unit": unit, "records": count, "tokens_m": round(done / 1e6, 1),
                                  "quota_m": round(quota / 1e6, 1)}), flush=True)
            summary[name] = {"records": records, "english_tokens_m": round(done / 1e6, 1), "quota_m": round(quota / 1e6, 1)}
    body = json.dumps({"wave": args.wave, "sources": summary}, indent=1).encode()
    s3.put_object(Bucket=bucket, Key=f"{prefix}/shards/wave-{args.wave}.json", Body=body)
    if args.final:
        s3.put_object(Bucket=bucket, Key=f"{prefix}/shards/COMPLETE.json", Body=body)
    print(body.decode(), flush=True)


if __name__ == "__main__":
    main()
