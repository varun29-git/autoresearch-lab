"""Extract (question, think, answer) from Nemotron-Cascade-2-SFT-Data and shard by language.

Produces per-language JSONL shards + a manifest, ready for translate_worker.py.

Usage:
  python extract_cascade.py --outdir /data/cascade_indic --problems 100000 [--max-per-config 500000]
"""
import argparse
import hashlib
import json
import os
import re

from datasets import load_dataset

LANG_SPLIT = {  # allocation from speaker size x Spark weakness (see plan doc)
    "hin_Deva": 0.20, "ben_Beng": 0.14, "tam_Taml": 0.14, "tel_Telu": 0.13,
    "kan_Knda": 0.16, "guj_Gujr": 0.12, "mar_Deva": 0.11,
}
LANG_NAMES = {
    "hin_Deva": "Hindi", "ben_Beng": "Bengali", "tam_Taml": "Tamil",
    "tel_Telu": "Telugu", "kan_Knda": "Kannada", "guj_Gujr": "Gujarati", "mar_Deva": "Marathi",
}
SHARD_SIZE = 5000

BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def split_assistant(content):
    """Return (think, final_answer). Handles both think and empty-think variants."""
    if "</think>" in content:
        think, rest = content.split("</think>", 1)
        think = think.replace("<think>", "").strip()
        return think, rest.strip()
    return "", content.strip()


def norm_text(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())[:400]


def load_eval_contamination():
    """Normalized question text from our eval sets — exact/near-dup filter (approximate)."""
    bad = set()
    try:
        for repo, cfg, qcol in [("sarvamai/gsm8k-indic", "en", "original_question")]:
            ds = load_dataset(repo, cfg, split="test")
            for r in ds:
                bad.add(norm_text(r[qcol]))
    except Exception as e:
        print(f"contamination load warning: {e}")
    return bad


def extract_rows(config, limit):
    ds = load_dataset("nvidia/Nemotron-Cascade-2-SFT-Data", config,
                      split="train[:120000]")
    n = 0
    for row in ds:
        msgs = row.get("messages", [])
        if len(msgs) < 3:
            continue
        user = next((m for m in msgs if m["role"] == "user"), None)
        asst = next((m for m in reversed(msgs) if m["role"] == "assistant"), None)
        if not user or not asst:
            continue
        q = user["content"].strip()
        if not (30 < len(q) < 2000):
            continue
        think, answer = split_assistant(asst["content"])
        if not answer:
            continue
        m = BOXED_RE.search(answer)
        gold = m.group(1).strip() if m else None
        yield {"question": q, "think": think, "answer": answer,
               "gold": gold, "source": f"cascade2/{config}"}
        n += 1
        if n >= limit:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--problems", type=int, default=100000)
    ap.add_argument("--max-per-config", type=int, default=500000)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    contamination = load_eval_contamination()
    pool = []
    for cfg in ["math", "science"]:
        print(f"extracting {cfg}...", flush=True)
        for r in extract_rows(cfg, args.max_per_config):
            if norm_text(r["question"]) in contamination:
                continue
            pool.append(r)
    print(f"pool after filtering+decontamination: {len(pool)}", flush=True)
    pool = pool[:args.problems]
    assert len(pool) >= args.problems * 0.9, "not enough problems after filtering"

    total_original = len(pool)
    manifest = {"total": total_original, "languages": {}}
    for code, share in LANG_SPLIT.items():
        n = int(total_original * share)
        subset, pool = pool[:n], pool[n:]
        lang_dir = os.path.join(args.outdir, code)
        os.makedirs(lang_dir, exist_ok=True)
        n_shards = 0
        for i in range(0, len(subset), SHARD_SIZE):
            shard = subset[i:i + SHARD_SIZE]
            path = os.path.join(lang_dir, f"shard_{i // SHARD_SIZE:04d}.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for r in shard:
                    rid = hashlib.sha1((r["question"] + code).encode()).hexdigest()[:16]
                    rec = {"id": rid, "tgt": code, "tgt_name": LANG_NAMES[code], **r}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_shards += 1
        manifest["languages"][code] = {"problems": len(subset), "shards": n_shards,
                                       "language_name": LANG_NAMES[code]}
        print(f"{code}: {len(subset)} problems, {n_shards} shards", flush=True)

    with open(os.path.join(args.outdir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
