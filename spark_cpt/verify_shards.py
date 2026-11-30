"""Independent verification of packed Spark shards before training reads them.

Does not trust the packer's own audit: every payload row is re-derived from its
descriptor under the Spark token contract (BOS 0 at every segment start, EOD 1
only at a true document end, pad 2 after the last segment, no other control ID).
Also checks file hashes, receipt totals, plan quotas, frozen held-out families,
eval-panel text hashes, duplicate fragments, and (on a sample) that decoding and
re-encoding with the full frozen tokenizer reproduces the stored IDs.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np

CONTRACT = {"eod": 1, "pad": 2, "bos": 0}
CONTROL = np.zeros(65536, dtype=bool)   # filled from the tokenizer's added tokens in initialize()
LENGTH = 4096
_STATE = {}


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""): digest.update(block)
    return digest.hexdigest()


def local(root, spec):
    return Path(root) / spec["uri"].rsplit("/", 1)[1]


def initialize(tokenizer, exclusions, eval_set):
    from tokenizers import Tokenizer
    _STATE["tokenizer"] = Tokenizer.from_file(tokenizer)
    CONTROL[[int(t["id"]) for t in json.loads(Path(tokenizer).read_text())["added_tokens"]]] = True
    if CONTROL.sum() < 3 or not CONTROL[[0, 1, 2]].all(): raise ValueError("tokenizer has no Spark control IDs")
    families, docs, rows = set(), set(), set()
    with open(exclusions) as stream:
        for line in stream:
            item = json.loads(line); families.add(item["family_id"])
            for place in item["locations"]:
                if place.get("doc_id"): docs.add(str(place["doc_id"]))
                if place.get("row_key"): rows.add(str(place["row_key"]))
    _STATE["excluded"] = (families, docs, rows)
    _STATE["eval"] = {hashlib.sha256(json.loads(line)["text"].encode()).hexdigest() for line in open(eval_set, encoding="utf-8")}


def script(text):
    names = Counter(unicodedata.name(c, "?").split()[0] for c in text[:2000] if c.isalpha())
    return names.most_common(1)[0][0] if names else "NONE"


def verify(receipt_path, root, sample, hashes):
    try:
        import orjson as fast
        loads = fast.loads
    except ImportError:
        loads = json.loads
    receipt = json.loads(Path(receipt_path).read_text()); errors = Counter(); name = Path(receipt_path).name
    if receipt.get("token_contract") != CONTRACT or receipt["sequence_length"] != LENGTH: errors["contract"] += 1
    paths = {k: local(root, receipt[k]) for k in ("payload", "index", "index_offsets")}
    for key, path in paths.items():
        if path.stat().st_size != receipt[key]["bytes"]: errors["file_size"] += 1
        elif hashes and file_sha(path) != receipt[key]["sha256"]: errors["file_sha256"] += 1
    payload = np.memmap(paths["payload"], dtype="<u2", mode="r").reshape(-1, LENGTH)
    offsets = np.fromfile(paths["index_offsets"], dtype="<u8")
    metadata = np.memmap(paths["index"], dtype=np.uint8, mode="r")
    if len(payload) != receipt["sequences"] or len(offsets) != len(payload) + 1 or offsets[-1] != len(metadata):
        errors["geometry"] += 1
    histogram = np.zeros(65536, dtype=np.int64)
    for start in range(0, len(payload), 2048):
        histogram += np.bincount(payload[start:start + 2048].ravel(), minlength=65536)
    if histogram[CONTROL].sum() != histogram[:3].sum(): errors["control_id_in_payload"] += 1
    totals = Counter(); keys = []; scripts = Counter(); reencode = Counter(); segments_seen = 0
    families, docs, rows = _STATE["excluded"]; tokenizer = _STATE["tokenizer"]
    stride = max(1, len(payload) // max(1, sample))
    for number in range(len(payload)):
        row = np.asarray(payload[number]); descriptor = loads(metadata[int(offsets[number]):int(offsets[number + 1])].tobytes())
        cursor = 0; starts = []; ends = []; targets = 0
        for item in descriptor["segments"]:
            start, end, content = item["start"], item["end"], item["content_tokens"]; document = item["document"]
            if start != cursor or end - start - 1 - int(item["eod_input"]) != content or content <= 0: errors["segment_geometry"] += 1
            if item["eod_input"] and not item["document_end"]: errors["eod_without_document_end"] += 1
            label = item["last_label"]
            if label is not None and (label != CONTRACT["eod"] or not item["document_end"] or item["eod_input"]):
                errors["unexpected_lookahead_label"] += 1
            if item["document_end"] and not item["eod_input"] and label is None: errors["document_end_unscored"] += 1
            starts.append(start); cursor = end; targets += content + int(item["eod_input"]) + int(label is not None)
            if item["eod_input"]: ends.append(end - 1)
            if (document.get("split_family_id") in families or str(document["doc_id"]) in docs or document.get("row_key") in rows):
                errors["heldout_document_in_training"] += 1
            if document.get("source_text_sha256") in _STATE["eval"]: errors["eval_panel_text_in_training"] += 1
            keys.append(int(document["source_text_sha256"][:15], 16) ^ (item["document_offset"] * 0x9E3779B97F4A7C15 & (1 << 60) - 1))
        segments_seen += len(starts)
        if cursor != descriptor["used_slots"] or cursor + descriptor["padding_slots"] != LENGTH: errors["slot_accounting"] += 1
        if not np.array_equal(np.flatnonzero(row == CONTRACT["bos"]), starts): errors["bos_not_exactly_at_segment_starts"] += 1
        if not np.array_equal(np.flatnonzero(row == CONTRACT["eod"]), ends): errors["eod_not_exactly_at_document_ends"] += 1
        if not np.array_equal(np.flatnonzero(row == CONTRACT["pad"]), np.arange(cursor, LENGTH)): errors["pad_not_exactly_tail"] += 1
        if targets != descriptor["valid_targets"] or len(starts) != descriptor.get("synthetic_tokens", 0): errors["target_accounting"] += 1
        for field in ("content_tokens", "valid_targets", "used_slots", "padding_slots", "synthetic_tokens"):
            totals[field] += descriptor.get(field, 0)
        if number % stride == 0:
            from production.document_packing import decode_pack
            labels, positions, segment_ids = decode_pack(row, descriptor, **CONTRACT)
            if int(np.count_nonzero(labels != -100)) != targets: errors["oracle_target_count"] += 1
            scored = labels[labels != -100]
            if CONTROL[scored[scored != CONTRACT["eod"]]].any(): errors["control_id_label"] += 1
            if any(positions[s] != 0 for s in starts) or np.any(segment_ids[cursor:] != -1): errors["oracle_positions"] += 1
            for item in descriptor["segments"]:
                if item["document_offset"] == 0 and item["document_end"] and item["eod_input"]:
                    ids = row[item["start"] + 1:item["end"] - 1].tolist(); text = tokenizer.decode(ids, skip_special_tokens=False)
                    again = tokenizer.encode(text, add_special_tokens=False).ids
                    reencode["checked"] += 1; reencode["identical"] += again == ids
                    if hashlib.sha256(text.encode()).hexdigest() == item["document"]["source_text_sha256"]: reencode["text_sha_matches_source"] += 1
                    scripts[script(text)] += 1
                    break
    for field in ("sequences", "content_tokens", "valid_targets", "used_slots", "padding_slots", "synthetic_tokens"):
        if field != "sequences" and totals[field] != receipt.get(field, 0): errors["receipt_totals"] += 1
    return {"receipt": name, "leaf": receipt["leaf"], "stratum": receipt["stratum"], "sequences": len(payload),
            "segments": segments_seen, "totals": dict(totals), "errors": dict(errors), "scripts": dict(scripts),
            "reencode": dict(reencode), "keys": np.asarray(keys, dtype=np.uint64),
            "bos": int(histogram[0]), "eod": int(histogram[1]), "pad": int(histogram[2])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", required=True); parser.add_argument("--root", required=True)
    parser.add_argument("--tokenizer", required=True); parser.add_argument("--exclusions", required=True)
    parser.add_argument("--eval-set", required=True); parser.add_argument("--quotas")
    parser.add_argument("--output", required=True); parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sample", type=int, default=64, help="oracle/re-encode rows per shard")
    parser.add_argument("--skip-hashes", action="store_true")
    args = parser.parse_args()
    receipts = sorted(Path(args.receipts).glob("*.json"))
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(args.tokenizer, args.exclusions, args.eval_set)) as pool:
        results = list(pool.map(verify, map(str, receipts), [args.root] * len(receipts),
                                [args.sample] * len(receipts), [not args.skip_hashes] * len(receipts)))
    keys = np.concatenate([r.pop("keys") for r in results]); unique = len(np.unique(keys))
    errors = Counter(); leaves = Counter(); languages = Counter(); totals = Counter(); reencode = Counter(); scripts = {}
    for r in results:
        errors.update(r["errors"]); leaves[r["leaf"]] += r["totals"]["content_tokens"]; reencode.update(r["reencode"])
        languages[r["leaf"].split("/")[0]] += r["totals"]["content_tokens"]; totals.update(r["totals"])
        totals["sequences"] += r["sequences"]; totals["segments"] += r["segments"]
        scripts.setdefault(r["leaf"], Counter()).update(r["scripts"])
    report = {"shards": len(results), "totals": dict(totals), "errors": dict(errors),
              "duplicate_fragments": int(len(keys) - unique), "reencode": dict(reencode),
              "language_content_tokens": dict(sorted(languages.items())),
              "language_share": {k: round(v / totals["content_tokens"], 5) for k, v in sorted(languages.items())},
              "dominant_script_by_leaf": {k: dict(v.most_common(3)) for k, v in sorted(scripts.items())},
              "shards_with_errors": [(r["receipt"], r["errors"]) for r in results if r["errors"]]}
    if args.quotas:
        quotas = json.loads(Path(args.quotas).read_text()); quotas = quotas.get("warmup10b", quotas)
        report["quota_mismatches"] = {k: [quotas.get(k), leaves.get(k)] for k in sorted(set(quotas) | set(leaves))
                                      if quotas.get(k) != leaves.get(k)}
    report["passed"] = not errors and not report["duplicate_fragments"] and not report.get("quota_mismatches")
    Path(args.output).write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "dominant_script_by_leaf"}, indent=1, ensure_ascii=False))


if __name__ == "__main__": main()
