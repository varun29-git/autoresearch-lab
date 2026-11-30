"""Unread rows of a running window, re-weighted, as receipts for a continuation run.

The first ``updates * sequences_per_update`` global indices of the window's mixture are
the rows already trained; every other row is unread. Each shard keeps its unread rows in
full or down to a per-source fraction (fixed hash order), written as a row subset that
``data.SparkPackedData`` reads in place of the whole shard. Rows left out stay unread
and are listed, so a later window can still use them.

    python -m spark_cpt.window_remainder --receipts W/receipts --data-root W/shards \
        --seed spark-v5c4-cpt --block-sequences 512 --updates 6960 --sequences-per-update 512 \
        --keep keep.json --output W/remainder-u6960
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from production.packed_mixture import PackedMixture, seed64
from spark_cpt.data import file_sha, local_path as local

STALE = ("content_tokens", "valid_targets", "used_slots", "padding_slots", "synthetic_tokens")


def fraction(rules, shard):
    name = f"{shard['leaf']} {shard['stratum']}"
    for pattern, value in rules:
        if pattern in name:
            return value
    return 1.0


def content_tokens(root, shard, rows):
    offsets = np.memmap(local(root, shard["index_offsets"]), dtype="<u8", mode="r")
    metadata = np.memmap(local(root, shard["index"]), dtype=np.uint8, mode="r")
    return sum(json.loads(metadata[int(offsets[r]):int(offsets[r + 1])].tobytes())["content_tokens"] for r in rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--receipts", required=True); p.add_argument("--data-root", required=True)
    p.add_argument("--seed", required=True); p.add_argument("--block-sequences", type=int, required=True)
    p.add_argument("--updates", type=int, required=True); p.add_argument("--sequences-per-update", type=int, required=True)
    p.add_argument("--keep", required=True, help='JSON list of [substring of "leaf stratum", fraction]; first match wins')
    p.add_argument("--output", required=True)
    a = p.parse_args()
    rules = json.loads(Path(a.keep).read_text())
    paths = sorted(Path(a.receipts).glob("*.json"))
    shards = [json.loads(path.read_text()) for path in paths]
    if any(s.get("row_subset") for s in shards):
        raise ValueError("receipts are already a remainder")
    mixture = PackedMixture(shards, seed=a.seed, block_sequences=a.block_sequences)
    trained = a.updates * a.sequences_per_update
    if trained > mixture.total_sequences:
        raise ValueError("more updates than the window holds")
    read = {s["payload"]["uri"]: np.zeros(s["sequences"], dtype=bool) for s in shards}
    for index in range(trained):
        shard, row = mixture.locate(index)
        read[shard["payload"]["uri"]][row] = True
    if sum(int(mask.sum()) for mask in read.values()) != trained:
        raise ValueError("mixture replay did not visit each trained row once")

    out = Path(a.output); (out / "receipts" / "subsets").mkdir(parents=True, exist_ok=True)
    root = Path(a.data_root)
    summary = defaultdict(lambda: defaultdict(int))
    for path, shard in zip(paths, shards):
        uri = shard["payload"]["uri"]
        unread = np.flatnonzero(~read[uri])
        order = np.random.default_rng(seed64(a.seed + "/remainder/" + shard["payload"]["sha256"])).permutation(len(unread))
        keep = np.sort(unread[order[:round(fraction(rules, shard) * len(unread))]]).astype(np.int64)
        key = f"{shard['leaf']} | {shard['stratum']}"
        summary[key]["sequences"] += shard["sequences"]; summary[key]["trained"] += int(read[uri].sum())
        summary[key]["unread"] += len(unread); summary[key]["kept"] += len(keep)
        if not len(keep):
            continue
        tokens = content_tokens(root, shard, keep)
        summary[key]["kept_content_tokens"] += tokens
        name = f"subsets/{shard['payload']['sha256'][:24]}.npy"
        np.save(out / "receipts" / name, keep)
        receipt = {k: v for k, v in shard.items() if k not in STALE} | {
            "sequences": len(keep), "content_tokens": tokens,
            "row_subset": {"file": name, "sha256": file_sha(out / "receipts" / name),
                           "payload_sequences": shard["sequences"], "unread_rows": len(unread),
                           "source_receipt": path.name, "source_receipt_sha256": file_sha(path),
                           "trained_global_indices": trained, "keep_fraction": fraction(rules, shard)}}
        (out / "receipts" / path.name).write_text(json.dumps(receipt, indent=1))
    report = {"schema": "spark_window_remainder_v1", "seed": a.seed, "block_sequences": a.block_sequences,
              "updates": a.updates, "sequences_per_update": a.sequences_per_update, "trained_sequences": trained,
              "window_sequences": mixture.total_sequences, "rules": rules,
              "rules_sha256": hashlib.sha256(json.dumps(rules).encode()).hexdigest(),
              "sources": {k: dict(v) for k, v in sorted(summary.items())}}
    (out / "REMAINDER.json").write_text(json.dumps(report, indent=1))
    kept = sum(v["kept"] for v in summary.values()); tokens = sum(v["kept_content_tokens"] for v in summary.values())
    print(json.dumps({"trained": trained, "kept_sequences": kept, "kept_content_tokens": tokens,
                      "updates_available": kept // a.sequences_per_update}))


if __name__ == "__main__":
    main()
