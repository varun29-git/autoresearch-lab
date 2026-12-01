"""Read-only packed-SFT extraction; URLs and SFT root come from the environment."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import urllib.request

import numpy as np
from tokenizers import Tokenizer

STAGES = (4096, 8192, 16384, 32768)
SOURCES = {"en_sci2mcq", "sci2m"}
ROLE = re.compile(r"<\|(System|User|Tool|Developer|Bot)\|>")
END = ("<｜end▁of▁sentence｜>", "<｜end▁of▁text｜>")


def answer_body(body):
    for token in END:
        body = body.replace(token, "")
    body = body.strip()
    if "</think>" in body:
        body = body.split("</think>")[-1].strip()
    return body


def answer_from_ids(tokenizer, ids, spans):
    if not spans:
        return None
    _, hi = spans[-1]
    text = tokenizer.decode(ids[:hi].tolist(), skip_special_tokens=False)
    marks = list(ROLE.finditer(text))
    bots = [i for i, mark in enumerate(marks) if mark.group(1) == "Bot"]
    if not bots:
        return None
    index = bots[-1]
    end = marks[index + 1].start() if index + 1 < len(marks) else len(text)
    return answer_body(text[marks[index].end():end]) or None


def documents(sft_root, wanted):
    for cap in STAGES:
        shard_dir = Path(sft_root) / f"stage-{cap}" / "shards"
        for meta_path in sorted(shard_dir.glob("part-*.segments.jsonl")):
            offsets = np.fromfile(meta_path.with_name(meta_path.name.replace(".segments.jsonl", ".offsets.uint64")), dtype="<u8")
            raw = Path(meta_path).read_bytes()
            for row in range(len(offsets) - 1):
                descriptor = json.loads(raw[int(offsets[row]):int(offsets[row + 1])])
                for index, segment in enumerate(descriptor["segments"]):
                    doc = segment["document"]
                    if doc["source"] in SOURCES and doc["id"] in wanted and segment["loss_spans"]:
                        yield cap, str(meta_path), row, index, doc["id"]
            del raw


def extract(sft_root, tokenizer_path, wanted):
    wanted = set(wanted)
    by_shard = defaultdict(list)
    seen = set()
    for cap, meta_path, row, index, item_id in documents(sft_root, wanted):
        if item_id in seen:
            raise RuntimeError(f"duplicate science ID: {item_id}")
        seen.add(item_id)
        by_shard[meta_path].append((cap, row, index, item_id))
    tokenizer = Tokenizer.from_file(tokenizer_path)
    answers = {}
    for meta_path, entries in sorted(by_shard.items()):
        stem = meta_path[:-len(".segments.jsonl")]
        payload = np.memmap(stem + ".uint16", dtype="<u2", mode="r").reshape(-1, entries[0][0])
        offsets = np.fromfile(stem + ".offsets.uint64", dtype="<u8")
        raw = Path(meta_path).read_bytes()
        for _, row, index, item_id in sorted(entries):
            descriptor = json.loads(raw[int(offsets[row]):int(offsets[row + 1])])
            segment = descriptor["segments"][index]
            if segment["document"]["id"] != item_id:
                raise RuntimeError(f"misaligned science ID: {item_id}")
            ids = np.asarray(payload[row])[segment["start"]:segment["end"]]
            answer = answer_from_ids(tokenizer, ids, segment["loss_spans"])
            if answer:
                answers[item_id] = answer
        del payload, raw
    return answers


def main():
    if os.environ.get("WANTED_JSON"):
        wanted = set(json.loads(os.environ["WANTED_JSON"]))
    elif os.environ.get("WANTED_URL"):
        with urllib.request.urlopen(os.environ["WANTED_URL"], timeout=120) as response:
            wanted = set(json.loads(response.read()))
    else:
        with urllib.request.urlopen(os.environ["GATE_GET_URL"], timeout=120) as response:
            rows = [json.loads(line) for line in response.read().decode().splitlines() if line.strip()]
        wanted = {row["id"] for row in rows if row["pool"] == "science"}
    answers = extract("/data/spark_cpt/sft_v1", "/data/spark_cpt/tokenizer/v5/tokenizer.json", wanted)
    missing = sorted(wanted - set(answers))
    print(json.dumps({"wanted": len(wanted), "answers": len(answers), "missing": missing}), flush=True)
    if missing:
        raise RuntimeError("refusing to evaluate science without every raw teacher answer")
    if not os.environ.get("ANSWERS_PUT_URL"):
        print("ANSWERS_JSON=" + json.dumps(answers, ensure_ascii=False), flush=True)
        return
    result = subprocess.run(
        ["curl", "-sS", "-f", "--retry", "5", "--retry-all-errors", "-X", "PUT",
         "--data-binary", "@-", os.environ["ANSWERS_PUT_URL"], "-o", "/dev/null"],
        input=json.dumps(answers, ensure_ascii=False).encode(), capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"answer upload failed: {result.stderr.decode('utf-8', 'replace')[-1000:]}")


if __name__ == "__main__":
    main()
