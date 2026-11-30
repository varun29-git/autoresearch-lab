"""Decode a stratified text sample from packed curriculum shards.

Each packed row is 4096 uint16 ids in the frozen 65k tokenizer. The row's
JSONL descriptor lists document segments by [start, end). A segment is decoded
on its own; the eod marker is not part of the text.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from terminus.tokenizer65k import ATOM_REVISION_SHA256, Frozen65kTokenizer

SEQ = 4096


def shard_rows(root, shard):
    payload = np.memmap(root / shard["path"], dtype=np.uint16, mode="r")
    base = str(shard["path"])[: -len(".uint16")]
    offsets = np.fromfile(root / (base + ".offsets.uint64"), dtype=np.uint64)
    index = (root / (base + ".segments.jsonl")).read_bytes()
    return payload, offsets, index


def decode_span(tokenizer, span):
    """Decode, trimming up to three edge tokens when packing split a UTF-8 character."""
    for left in range(4):
        for right in range(4):
            try:
                return tokenizer.decode(span[left:len(span) - right])
            except UnicodeDecodeError:
                continue
    return None


def decode_row(tokenizer, payload, offsets, index, row):
    descriptor = json.loads(index[int(offsets[row]):int(offsets[row + 1])])
    ids = payload[row * SEQ:(row + 1) * SEQ]
    texts = []
    for segment in descriptor["segments"]:
        span = [int(x) for x in ids[segment["start"]:segment["end"]] if int(x) >= 32]
        text = decode_span(tokenizer, span) if span else None
        if text:
            texts.append(text)
    return texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--fraction", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tokenizer = Frozen65kTokenizer(args.tokenizer, expected_sha256=ATOM_REVISION_SHA256)
    manifest = json.loads(Path(args.manifest).read_text())
    root = Path(args.data_root)
    rng = random.Random(args.seed)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with out.open("w", encoding="utf-8") as handle:
        for shard in manifest["shards"]:
            if shard["split"] != args.split:
                continue
            payload, offsets, index = shard_rows(root, shard)
            rows = len(offsets) - 1
            take = max(1, round(rows * args.fraction))
            for row in sorted(rng.sample(range(rows), min(take, rows))):
                for text in decode_row(tokenizer, payload, offsets, index, row):
                    handle.write(json.dumps({"language": shard["language"], "source": shard["source"],
                                             "text": text}, ensure_ascii=False) + "\n")
                    written += 1
    print(json.dumps({"output": str(out), "documents": written}))


if __name__ == "__main__":
    main()
