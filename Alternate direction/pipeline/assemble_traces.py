"""Assemble Spark-format thinking traces from translated Q+A.

For each translated doc: Indic question + marker line + English think + Indic answer.
Produces the three mode variants (high/low/none) and writes CPT/SFT splits.

Usage: python assemble_traces.py --translated-dir /data/translated --outdir /data/traces
"""
import argparse
import glob
import json
import os

MARKER = "The user is asking in {lang}, so I should respond in {lang}."
MODE_SHARE = {"high": 0.4, "low": 0.3, "none": 0.3}


def load_source(translated_dir):
    by_id = {}
    for lang_dir in sorted(glob.glob(os.path.join(translated_dir, "*_Deva")) +
                           glob.glob(os.path.join(translated_dir, "*_Beng")) +
                           glob.glob(os.path.join(translated_dir, "*_Taml")) +
                           glob.glob(os.path.join(translated_dir, "*_Telu")) +
                           glob.glob(os.path.join(translated_dir, "*_Knda")) +
                           glob.glob(os.path.join(translated_dir, "*_Gujr"))):
        for shard in sorted(glob.glob(os.path.join(lang_dir, "shard_*.jsonl"))):
            src = {}
            with open(shard, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    src[r["id"]] = r
            tr_path = os.path.join(lang_dir, "translations.jsonl")
            if not os.path.exists(tr_path):
                continue
            with open(tr_path, encoding="utf-8") as f:
                for line in f:
                    t = json.loads(line)
                    s = src.get(t["id"])
                    if s:
                        by_id[t["id"]] = {**s, **t}
    return list(by_id.values())


def build_record(d, mode):
    lang = d["tgt_name"]
    think_en = d["think"]
    if mode == "none":
        think_part = ""
    elif mode == "low":
        think_part = " ".join(think_en.split(". ")[:2]).strip()
    else:
        think_part = think_en
    marker = MARKER.format(lang=lang) + ("\n\n" if think_part else "")
    assistant = f"<think>{marker}{think_part}</think>{d['translation']}"
    return {
        "id": d["id"], "tgt": d["tgt"], "mode": mode,
        "messages": [
            {"role": "system", "content": ""},
            {"role": "user", "content": d["question"]},
            {"role": "assistant", "content": assistant},
        ],
        "gold": d.get("gold"),
        "source": d.get("source"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--translated-dir", required=True)
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    docs = load_source(args.translated_dir)
    print(f"usable translated docs: {len(docs)}", flush=True)

    for split in ["cpt", "sft"]:
        os.makedirs(os.path.join(args.outdir, split), exist_ok=True)
    counts = {m: 0 for m in MODE_SHARE}
    for i, d in enumerate(docs):
        # deterministic mode assignment per doc (stable across runs)
        mode = "high" if i % 10 < 4 else ("low" if i % 10 < 7 else "none")
        rec = build_record(d, mode)
        with open(os.path.join(args.outdir, "cpt", "traces.jsonl"), "a",
                  encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        # SFT = unique, verifiable subset only (no repetition; gold must exist)
        if rec["gold"]:
            with open(os.path.join(args.outdir, "sft", "traces.jsonl"), "a",
                      encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[mode] += 1
    print(f"mode counts: {counts}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
