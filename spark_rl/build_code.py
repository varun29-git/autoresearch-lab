"""Build the code specialist dataset from openbmb/UltraData-RL-2609 Code.

The previous code pool was 814 rows, far below the 10k the recipe needs.
UltraData-RL-2609 Code provides verified stdin/stdout and function-call
problems with input/output tests, which match the sandbox harness.

Usage:
    python -m spark_rl.build_code --out /data/spark_rl_2026/data/code_v2
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from spark_rl.data import normalize_ultradata_rl_row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ultradata", type=int, default=20000)
    ap.add_argument("--heldout-frac", type=float, default=0.05)
    ap.add_argument("--min-heldout", type=int, default=200)
    args = ap.parse_args()

    from datasets import load_dataset

    rows = []
    ds = load_dataset("openbmb/UltraData-RL-2609", "Code", split="train", streaming=True)
    for idx, r in enumerate(ds):
        if len(rows) >= args.max_ultradata:
            break
        item = normalize_ultradata_rl_row(r, config="Code", idx=idx)
        if item is not None:
            rows.append(item)
        if idx % 5000 == 0:
            print(json.dumps({"idx": idx, "kept": len(rows)}), flush=True)

    print(json.dumps({"ultradata_kept": len(rows)}), flush=True)
    if not rows:
        raise SystemExit("no UltraData-RL Code rows normalized")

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
        "sources": dict(Counter(r["source"] for r in train)),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
