"""Validate translated outputs: numeric-answer match vs gold + sample report.

Usage: python validate_outputs.py --translated-dir /data/translated [--sample 20]
"""
import argparse
import glob
import json
import os
import re
import random


def extract_num(text):
    m = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if m:
        return m[-1].replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--translated-dir", required=True)
    ap.add_argument("--sample", type=int, default=20)
    args = ap.parse_args()

    total = with_gold = matched = 0
    samples = []
    for path in glob.glob(os.path.join(args.translated_dir, "*", "translations.jsonl")):
        lang = os.path.basename(os.path.dirname(path))
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            total += 1
            if not r.get("gold"):
                continue
            with_gold += 1
            pred = extract_num(r["translation"])
            try:
                ok = pred is not None and abs(float(pred) - float(str(r["gold"]).replace(",", ""))) < 1e-4
            except ValueError:
                ok = False
            matched += int(ok)
            if len(samples) < args.sample and not ok:
                samples.append({"lang": lang, "id": r["id"], "gold": r["gold"],
                                "pred": pred, "translation": r["translation"][:200]})
    print(f"total={total} with_gold={with_gold} numeric_match={matched} "
          f"({100 * matched / max(with_gold, 1):.2f}%)")
    for s in samples:
        print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
