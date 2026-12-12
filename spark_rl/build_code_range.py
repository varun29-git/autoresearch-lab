"""Build the code specialist dataset from UltraData-RL Code part-06.

part-06 is the densest shard (p50 row ~9.6 KB, ~84 rows per 100 MB), so the
full 7.8 GB shard yields roughly 6k verified stdin/stdout and function-call
problems. Tests are capped per row to keep the normalized records small.

Usage:
    python -m spark_rl.build_code_range --out /data/spark_rl_2026/data/code_v2
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from spark_rl.data import normalize_ultradata_rl_row

URL = ("https://huggingface.co/datasets/openbmb/UltraData-RL-2609/resolve/main/"
       "data/Code/Code_part-06-of-12.jsonl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bytes", type=int, default=7_800_000_000)
    ap.add_argument("--max-tests", type=int, default=10)
    ap.add_argument("--heldout-frac", type=float, default=0.05)
    ap.add_argument("--min-heldout", type=int, default=200)
    args = ap.parse_args()

    import requests

    print(json.dumps({"downloading_bytes": args.bytes}), flush=True)
    resp = requests.get(URL, headers={"Range": f"bytes=0-{args.bytes - 1}"}, timeout=3600)
    resp.raise_for_status()
    body = resp.content
    print(json.dumps({"downloaded": len(body)}), flush=True)

    rows = []
    for idx, line in enumerate(body.split(b"\n")):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        item = normalize_ultradata_rl_row(rec, config="Code", idx=idx)
        if item is None:
            continue
        tests = item.get("gold", {}).get("tests") or []
        if len(tests) > args.max_tests:
            item["gold"]["tests"] = tests[:args.max_tests]
        rows.append(item)
        if idx % 2000 == 0:
            print(json.dumps({"idx": idx, "kept": len(rows)}), flush=True)

    print(json.dumps({"kept": len(rows)}), flush=True)
    if not rows:
        raise SystemExit("no rows normalized")

    rng = random.Random(1701)
    rng.shuffle(rows)
    n_held = max(args.min_heldout, int(len(rows) * args.heldout_frac))
    heldout = rows[:n_held]
    train = rows[n_held:]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.jsonl", train), ("heldout.jsonl", heldout)):
        with (out / name).open("w", encoding="utf-8") as handle:
            for r in part:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps({
        "train": len(train), "heldout": len(heldout),
        "train_ids": len({r["id"] for r in train}),
        "heldout_ids": len({r["id"] for r in heldout}),
        "id_overlap": len({r["id"] for r in train} & {r["id"] for r in heldout}),
        "modes": dict(Counter(r["mode"] for r in train)),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
