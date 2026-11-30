"""Bodhan translation worker for the Indic SFT share (I5).

Input shards are JSONL records {id, lang, source, turns}, each turn
{role, content, translate} with optional English "think" that is never sent.
Translatable turns are cut at code fences (code is kept verbatim) and long
prose at paragraph breaks, so each request is one piece of plain prose. A
record is accepted only if every piece keeps its math spans, numbers and option
labels, is mostly in the target script, has a sane length and was not
truncated. Rejected records keep their full translation and the first failing
piece, so the checks can be retuned without translating again.

Worker k of N takes the shards whose name hashes to k, in name order, writes accepted.jsonl,
rejected.jsonl and stats.json per shard, and skips shards whose stats.json
already exists, so a spot interruption costs at most one shard.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import time

from spark_cpt.translate_bakeoff import DIGITS, LANGS, MATH

FENCE = re.compile(r"(```.*?```)", re.S)
LABEL = re.compile(r"\b[A-J]\s*[:.)]|\\boxed\{[^}]*\}")
PIECE_CHARS = 5000
MAX_PIECE_TOKENS = 8000


SPLITS = (r"(\n\s*\n)", r"(\n)", r"(?<=[.!?।])(\s+)")


def pack(text, level=0):
    """Prose cut into pieces of at most PIECE_CHARS, at blank lines, then lines, then sentences."""
    if len(text) <= PIECE_CHARS:
        return [text]
    if level == len(SPLITS):
        return [text[i:i + PIECE_CHARS] for i in range(0, len(text), PIECE_CHARS)]
    out, current = [], ""
    for unit in re.split(SPLITS[level], text):
        if current and len(current) + len(unit) > PIECE_CHARS:
            out.append(current); current = ""
        current += unit
    if current:
        out.append(current)
    return [piece for chunk in out for piece in pack(chunk, level + 1)]


def pieces(text):
    """Alternating prose/code parts; long prose is cut by pack()."""
    out = []
    for part in FENCE.split(text):
        if part.startswith("```") or not part.strip():
            out.append((False, part)); continue
        out.extend((bool(piece.strip()), piece) for piece in pack(part))
    return out


def span_key(span):
    """A math span up to whitespace, doubled backslashes, $$ versus $, × versus \\times, and
    punctuation or an unbalanced ) just inside its closing delimiter."""
    span = re.sub(r"\s+", "", span).replace("\\\\", "\\").replace("×", "\\times")
    span = re.sub(r"^\$\$(.*)\$\$$", r"$\1$", span, flags=re.S)
    while True:
        trimmed = re.sub(r"[.,;:]+(\$|\\\)|\\\])$", r"\1", span)
        if trimmed.count(")") > trimmed.count("("):
            trimmed = re.sub(r"\)(\$|\\\)|\\\])$", r"\1", trimmed)
        if trimmed == span:
            return span
        span = trimmed


def piece_ok(src, hyp, lang, finish):
    if finish == "length":
        return "truncated"
    if Counter(map(span_key, MATH.findall(src))) != Counter(map(span_key, MATH.findall(hyp))):
        return "math"
    if sorted(re.findall(r"\d+", src)) != sorted(re.findall(r"\d+", hyp.translate(DIGITS))):
        return "numbers"
    if Counter(LABEL.findall(src)) != Counter(LABEL.findall(hyp)):
        return "labels"
    lo, hi = LANGS[lang][2]
    letters = [c for c in MATH.sub("", hyp) if c.isalpha()]
    if letters and sum(lo <= ord(c) <= hi for c in letters) < 0.6 * len(letters):
        return "script"
    if not 0.5 <= len(hyp.strip()) / max(1, len(src.strip())) <= 3.0:
        return "length"
    return None


def owner(name, workers):
    return int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % workers


def usable(rec):
    """A shard line the translator can send. Anything else is counted and skipped."""
    if not isinstance(rec, dict) or not isinstance(rec.get("source"), str):
        return False
    if not isinstance(rec.get("lang"), str) or rec["lang"] not in LANGS:
        return False
    turns = rec.get("turns")
    if not isinstance(turns, list) or not turns:
        return False
    return all(isinstance(turn, dict) and isinstance(turn.get("content"), str) for turn in turns)


def load_records(path):
    """Split on newline only. Record text can contain U+2028, and splitlines() would cut it."""
    records, bad_lines = [], 0
    for line in path.read_text().split("\n"):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            bad_lines += 1
            continue
        if not usable(rec):
            bad_lines += 1
            continue
        records.append(rec)
    return records, bad_lines


def s3(*args):
    return subprocess.run(["aws", "s3", *args], check=False, capture_output=True, text=True)


def object_size(url):
    out = s3("ls", url)
    fields = out.stdout.split()
    if out.returncode != 0 or len(fields) < 2 or not fields[-2].isdigit():
        return None
    return int(fields[-2])


def fetch(url, local):
    """Download one object. A short or failed copy is not a shard, so the caller retries it."""
    local.unlink(missing_ok=True)
    if s3("cp", url, str(local)).returncode != 0 or not local.exists():
        local.unlink(missing_ok=True)
        return False
    size = object_size(url)
    if size is None or local.stat().st_size != size:
        local.unlink(missing_ok=True)
        return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="s3://.../shards/ holding shard-*.jsonl")
    parser.add_argument("--output", required=True, help="s3://.../translated/")
    parser.add_argument("--worker", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--work", default="/tmp/i5")
    parser.add_argument("--dtype", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument("--limit-shards", type=int, help="stop after this many shards (smoke tests)")
    args = parser.parse_args()
    from vllm import LLM, SamplingParams
    work = Path(args.work); work.mkdir(parents=True, exist_ok=True)
    llm = LLM(model="bodhan-ai/indic-translate", quantization=None if args.dtype == "bf16" else "fp8",
              dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=0.92,
              limit_mm_per_prompt={"image": 0, "video": 0})
    tokenizer = llm.get_tokenizer()
    finished = set()
    while args.limit_shards is None or len(finished) < args.limit_shards:
        listing = s3("ls", args.input.rstrip("/") + "/").stdout.split()
        shards = sorted(n for n in listing if n.startswith("shard-") and n.endswith(".jsonl"))
        mine = [n for n in shards if owner(n, args.workers) == args.worker and n not in finished]
        if not mine:
            if "COMPLETE.json" in listing:
                break
            time.sleep(300); continue
        name = mine[0]
        prefix = f"{args.output.rstrip('/')}/{name[:-6]}"
        if s3("ls", f"{prefix}/stats.json").returncode == 0:
            finished.add(name); continue
        local = work / name
        url = f"{args.input.rstrip('/')}/{name}"
        if not fetch(url, local):
            print(json.dumps({"shard": name, "retry": "download"}), flush=True)
            time.sleep(30)
            continue
        records, bad_lines = load_records(local)
        if not records:
            print(json.dumps({"shard": name, "retry": "unreadable", "bad_lines": bad_lines}), flush=True)
            local.unlink(missing_ok=True)
            time.sleep(30)
            continue
        jobs = []
        for r, rec in enumerate(records):
            for t, turn in enumerate(rec["turns"]):
                if turn.get("translate"):
                    for p, (translate, text) in enumerate(pieces(turn["content"])):
                        if translate:
                            jobs.append((r, t, p, rec["lang"], text))
        fails = {}
        for job in jobs:
            if len(tokenizer.encode(job[4], add_special_tokens=False)) > MAX_PIECE_TOKENS:
                fails.setdefault(job[0], {"reason": "too_long", "src": job[4][:3000], "hyp": ""})
        jobs = [job for job in jobs if job[0] not in fails]
        order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][4]))
        convs = [[{"role": "user", "content": f"Translate the following text into {LANGS[jobs[i][3]][1]}:\n\n"
                                              f"{jobs[i][4]}"}] for i in order]
        params = [SamplingParams(temperature=0, stop=["<turn|>"],
                                 max_tokens=min(4096, len(jobs[i][4]) // 2 + 256)) for i in order]
        start = time.time()
        outs = llm.chat(convs, params, use_tqdm=False)
        seconds = time.time() - start
        result, out_tokens = {}, 0
        for i, o in zip(order, outs):
            r, t, p, lang, text = jobs[i]
            hyp = o.outputs[0].text.strip(); out_tokens += len(o.outputs[0].token_ids)
            reason = piece_ok(text, hyp, lang, o.outputs[0].finish_reason)
            if reason and r not in fails:
                fails[r] = {"reason": reason, "src": text[:3000], "hyp": hyp[:3000]}
            result[r, t, p] = text[:len(text) - len(text.lstrip())] + hyp + text[len(text.rstrip()):]
        accepted, rejected = [], []
        for r, rec in enumerate(records):
            turns = []
            for t, turn in enumerate(rec["turns"]):
                if turn.get("translate"):
                    parts = pieces(turn["content"])
                    turn = turn | {"content": "".join(result.get((r, t, p), text) if translate else text
                                                      for p, (translate, text) in enumerate(parts)),
                                   "source_content": turn["content"]}
                turns.append(turn)
            done = rec | {"turns": turns, "translator": "bodhan-ai/indic-translate"}
            if r in fails:
                rejected.append(done | {"reason": fails[r]["reason"], "failed_piece": fails[r]})
            else:
                accepted.append(done)
        stats = {"shard": name, "records": len(records), "bad_lines": bad_lines, "accepted": len(accepted),
                 "rejected": dict(Counter(x["reason"] for x in rejected)), "pieces": len(jobs),
                 "rejected_by_source": dict(Counter(f"{x['source']}:{x['reason']}" for x in rejected)),
                 "input_chars": sum(len(j[4]) for j in jobs),
                 "output_tokens": out_tokens, "seconds": round(seconds, 1),
                 "output_tok_per_s": round(out_tokens / max(seconds, 1e-9), 1)}
        for fname, rows in (("accepted.jsonl", accepted), ("rejected.jsonl", rejected)):
            path = work / fname
            path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
            s3("cp", str(path), f"{prefix}/{fname}")
        (work / "stats.json").write_text(json.dumps(stats, indent=1))
        s3("cp", str(work / "stats.json"), f"{prefix}/stats.json")
        local.unlink()
        print(json.dumps(stats), flush=True)
        finished.add(name)


if __name__ == "__main__":
    main()
