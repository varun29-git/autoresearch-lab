"""Build the indic_if specialist dataset from ai4bharat/IndicIFEval.

The previous indic_if pool was 100% English (tasks_20k "if" rows + English
IF corpora), so the specialist was misnamed and the admission check that
requires >=100 native rows per Indic language was bypassed.

This script loads the seven native Indic splits, normalizes them to the
spark_rl item schema with check="ifeval_g", and writes a per-language
80/20 train/heldout split.

Usage:
    python -m spark_rl.build_indic_if --out /data/spark_rl_2026/data/indic_if
"""
from __future__ import annotations

import argparse
import ast
import json
import random
from collections import Counter
from pathlib import Path

LANGS = ["hi", "bn", "ta", "te", "mr", "gu", "kn"]
CAPS = {"off": 1536, "low": 3072, "high": 4096}


def deterministic_mode(text: str) -> str:
    return ["off", "low", "high"][sum(ord(c) for c in text) % 3]


def parse(value):
    if isinstance(value, str):
        try:
            return ast.literal_eval(value)
        except Exception:
            return None
    return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--heldout-frac", type=float, default=0.2)
    ap.add_argument("--min-heldout", type=int, default=20)
    ap.add_argument("--include-roman", action="store_true",
                    help="also include the romanized Indic splits")
    args = ap.parse_args()

    from datasets import load_dataset

    rows = []
    for cfg in ("indicifeval-ground", "indicifeval-trans"):
        for lang in LANGS:
            splits = [lang] + ([lang + "_roman"] if args.include_roman else [])
            for split in splits:
                ds = load_dataset("ai4bharat/IndicIFEval", cfg, split=split)
                kept = 0
                for r in ds:
                    ids = parse(r.get("instruction_id_list"))
                    kwargs = parse(r.get("kwargs"))
                    prompt = str(r.get("prompt") or "").strip()
                    if not ids or kwargs is None or not prompt:
                        continue
                    key = str(r.get("key") or len(rows))
                    item_id = f"indicifeval/{cfg}/{split}/{key}"
                    mode = deterministic_mode(item_id)
                    rows.append({
                        "id": item_id,
                        "family": item_id,
                        "domain": "indic_if",
                        "pool": "indic_if",
                        "check": "ifeval_g",
                        "gold": {"instruction_id_list": ids, "kwargs": kwargs},
                        "user": prompt,
                        "messages": [{"role": "user", "content": prompt}],
                        "tools": None,
                        "lang": lang,
                        "target": lang,
                        "script": "roman" if split.endswith("_roman") else "native",
                        "mode": mode,
                        "cap": CAPS[mode],
                        "source": f"ai4bharat/IndicIFEval:{cfg}:{split}",
                    })
                    kept += 1
                print(json.dumps({"cfg": cfg, "split": split, "kept": kept}), flush=True)

    by_lang: dict[str, list[dict]] = {}
    for r in rows:
        by_lang.setdefault(r["lang"], []).append(r)

    rng = random.Random(1701)
    train, heldout = [], []
    for lang, rs in by_lang.items():
        rng.shuffle(rs)
        n_held = max(args.min_heldout, int(len(rs) * args.heldout_frac))
        heldout.extend(rs[:n_held])
        train.extend(rs[n_held:])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train.jsonl", train), ("heldout.jsonl", heldout)):
        with (out / name).open("w", encoding="utf-8") as handle:
            for r in part:
                handle.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(json.dumps({
        "train": len(train), "heldout": len(heldout),
        "train_langs": dict(Counter(r["lang"] for r in train)),
        "heldout_langs": dict(Counter(r["lang"] for r in heldout)),
        "train_ids": len({r["id"] for r in train}),
        "heldout_ids": len({r["id"] for r in heldout}),
        "id_overlap": len({r["id"] for r in train} & {r["id"] for r in heldout}),
    }, indent=1), flush=True)


if __name__ == "__main__":
    main()
