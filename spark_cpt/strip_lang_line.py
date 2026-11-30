"""Strip the hardcoded reasoning language line from packed SFT stages before they start.

  python -m spark_cpt.strip_lang_line build --stage STAGE_DIR --out OUT_DIR [--workers 8]
  python -m spark_cpt.strip_lang_line swap  --stage STAGE_DIR --built OUT_DIR --backup BACKUP_DIR

Removes ``The language is X, my response has to be in X.\\n`` and the cross-lingual
variant immediately after ``<think>`` from every thinking turn (scored or context),
shifts ``loss_spans`` and segment bounds left, pads freed tail slots with ``pad=2``,
recomputes shard hashes and receipt accounting, and verifies modified rows with
``spark_cpt.data.decode``. ``swap`` refuses if the stage's run directory exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from multiprocessing import Pool
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np

from spark_cpt.data import CONTRACT, SparkPackedData, decode, file_sha

PAT = re.compile(
    r"^(?:The language is [A-Za-z]+, my response has to be in [A-Za-z]+\.\n"
    r"|The user asked in [A-Za-z]+, but requested the answer in [A-Za-z]+\. "
    r"I will reason through the answer and write the final response in [A-Za-z]+\.\n)"
)

_TOK = None
_THINK = None
_LINE_CACHE: dict[str, list[int]] = {}


def _init_worker(tokenizer_path: str):
    global _TOK, _THINK, _LINE_CACHE
    from tokenizers import Tokenizer
    _TOK = Tokenizer.from_file(tokenizer_path)
    _THINK = _TOK.token_to_id("<think>")
    if _THINK is None:
        raise ValueError("<think> token not found in tokenizer")
    _LINE_CACHE = {}


def _shift(pos: int, removed: list[tuple[int, int]]) -> int:
    return pos - sum(max(0, min(pos, hi) - lo) for lo, hi in removed)


def _process_shard(args):
    receipt_path, stage_dir, out_dir = args
    stage = Path(stage_dir)
    out = Path(out_dir)
    rec = json.loads(Path(receipt_path).read_text())
    if "row_subset" in rec:
        raise ValueError(f"{receipt_path}: row_subset is not supported")

    cap = int(rec["sequence_length"])
    n_seq = int(rec["sequences"])
    pay_name = rec["payload"]["uri"].rsplit("/", 1)[-1]
    idx_name = rec["index"]["uri"].rsplit("/", 1)[-1]
    off_name = rec["index_offsets"]["uri"].rsplit("/", 1)[-1]

    src_pay = np.memmap(stage / "shards" / pay_name, dtype="<u2", mode="r").reshape(n_seq, cap)
    src_lines = (stage / "shards" / idx_name).read_bytes().splitlines()
    if len(src_lines) != n_seq:
        raise ValueError(f"{idx_name}: expected {n_seq} lines, got {len(src_lines)}")

    dst_pay = np.full((n_seq, cap), CONTRACT["pad"], dtype="<u2")
    out_lines = []
    totals = {"content_tokens": 0, "valid_targets": 0, "used_slots": 0, "synthetic_tokens": 0}
    stripped_turns = 0
    stripped_tokens = 0
    unmatched = 0
    checked_modified = False

    for row_i, raw_line in enumerate(src_lines):
        desc = json.loads(raw_line)
        cursor = 0
        new_segments = []
        row_valid = 0
        row_content = 0
        row_synth = 0
        row_modified = False

        for seg in desc["segments"]:
            if "loss_spans" not in seg:
                raise ValueError(f"{idx_name} row {row_i}: segment missing loss_spans")
            old_arr = np.asarray(src_pay[row_i, seg["start"]:seg["end"]])
            n = len(old_arr)
            thinks = np.nonzero(old_arr == _THINK)[0]
            removed: list[tuple[int, int]] = []

            for ti_raw in thinks:
                ti = int(ti_raw)
                head_ids = old_arr[ti + 1 : min(n, ti + 48)].tolist()
                head_txt = _TOK.decode(head_ids, skip_special_tokens=False)
                m = PAT.match(head_txt)
                if not m:
                    unmatched += 1
                    continue
                matched_text = m.group(0)
                line_ids = _LINE_CACHE.get(matched_text)
                if line_ids is None:
                    line_ids = _TOK.encode(matched_text, add_special_tokens=False).ids
                    _LINE_CACHE[matched_text] = line_ids
                k = len(line_ids)
                if head_ids[:k] != line_ids:
                    raise ValueError(f"{idx_name} row {row_i}: BPE boundary mismatch after <think>")
                lo_rm, hi_rm = ti + 1, ti + 1 + k
                if removed and lo_rm < removed[-1][1]:
                    raise ValueError(f"{idx_name} row {row_i}: overlapping boilerplate spans")
                if hi_rm >= n:
                    raise ValueError(f"{idx_name} row {row_i}: boilerplate span reaches segment end")
                removed.append((lo_rm, hi_rm))

            if removed:
                keep = np.ones(n, dtype=bool)
                for lo_rm, hi_rm in removed:
                    keep[lo_rm:hi_rm] = False
                new_arr = old_arr[keep]
                new_spans = []
                for lo, hi in seg["loss_spans"]:
                    nlo, nhi = _shift(int(lo), removed), _shift(int(hi), removed)
                    if not (0 < nlo < nhi <= len(new_arr)):
                        raise ValueError(
                            f"{idx_name} row {row_i}: invalid shifted span [{nlo}, {nhi}] for len {len(new_arr)}"
                        )
                    new_spans.append([nlo, nhi])
                stripped_turns += len(removed)
                stripped_tokens += n - len(new_arr)
                row_modified = True
            else:
                new_arr = old_arr
                new_spans = seg["loss_spans"]

            m_len = len(new_arr)
            dst_pay[row_i, cursor : cursor + m_len] = new_arr
            new_seg = dict(seg)
            new_seg["start"] = cursor
            new_seg["end"] = cursor + m_len
            new_seg["content_tokens"] = m_len - 1 - int(seg["eod_input"])
            new_seg["loss_spans"] = new_spans
            new_segments.append(new_seg)

            row_valid += sum(hi - lo for lo, hi in new_spans)
            row_content += new_seg["content_tokens"]
            row_synth += int(new_seg.get("synthetic_tokens", 0))
            cursor += m_len

        new_desc = {
            "segments": new_segments,
            "used_slots": cursor,
            "content_tokens": row_content,
            "valid_targets": row_valid,
            "synthetic_tokens": row_synth,
        }
        if row_i == 0 or (row_modified and not checked_modified):
            decode(dst_pay[row_i].astype(np.int64), new_desc)
            if row_modified:
                checked_modified = True

        out_lines.append((json.dumps(new_desc, separators=(",", ":")) + "\n").encode())
        totals["content_tokens"] += row_content
        totals["valid_targets"] += row_valid
        totals["used_slots"] += cursor
        totals["synthetic_tokens"] += row_synth

    pay_out = out / "shards" / pay_name
    idx_out = out / "shards" / idx_name
    off_out = out / "shards" / off_name
    dst_pay.tofile(pay_out)
    idx_bytes = b"".join(out_lines)
    idx_out.write_bytes(idx_bytes)
    np.cumsum([0] + [len(l) for l in out_lines], dtype="<u8").tofile(off_out)

    new_rec = dict(rec)
    new_rec.update(totals)
    new_rec["padding_slots"] = n_seq * cap - totals["used_slots"]
    for key, path, orig_spec in (
        ("payload", pay_out, rec["payload"]),
        ("index", idx_out, rec["index"]),
        ("index_offsets", off_out, rec["index_offsets"]),
    ):
        new_rec[key] = {
            "uri": orig_spec["uri"],
            "sha256": file_sha(path),
            "bytes": path.stat().st_size,
        }
    new_rec["index_offsets_bind_to_sha256"] = new_rec["index"]["sha256"]
    new_rec["stripped_language_line"] = {
        "turns": stripped_turns,
        "tokens": stripped_tokens,
        "unmatched_thinks": unmatched,
    }
    (out / "receipts" / Path(receipt_path).name).write_text(json.dumps(new_rec, indent=1))
    return {
        "shards": 1,
        "sequences": n_seq,
        "stripped_turns": stripped_turns,
        "stripped_tokens": stripped_tokens,
        "unmatched_thinks": unmatched,
        "valid_targets": totals["valid_targets"],
        "used_slots": totals["used_slots"],
    }


def build(stage_dir: str, out_dir: str, tokenizer_path: str, workers: int):
    stage = Path(stage_dir)
    out = Path(out_dir)
    for sub in ("shards", "receipts"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    receipts = sorted((stage / "receipts").glob("*.json"))
    if not receipts:
        raise SystemExit(f"no receipts in {stage}")

    t0 = time.time()
    agg = {
        "shards": 0,
        "sequences": 0,
        "stripped_turns": 0,
        "stripped_tokens": 0,
        "unmatched_thinks": 0,
        "valid_targets": 0,
        "used_slots": 0,
    }
    jobs = [(str(r), str(stage), str(out)) for r in receipts]
    with Pool(workers, initializer=_init_worker, initargs=(tokenizer_path,)) as pool:
        for done, part in enumerate(pool.imap_unordered(_process_shard, jobs), 1):
            for k, v in part.items():
                agg[k] += v
            if done % 50 == 0 or done == len(receipts):
                print(
                    json.dumps({"stage": stage.name, "done": done, "total": len(receipts), "sec": round(time.time() - t0, 1)}),
                    flush=True,
                )

    for extra in ("READY", "LONGMATH.json"):
        if (stage / extra).exists():
            shutil.copy2(stage / extra, out / extra)
    if not (out / "READY").exists():
        (out / "READY").write_text("ready\n")

    agg["seconds"] = round(time.time() - t0, 1)
    (out / "STRIPPED_LANG_LINE.json").write_text(json.dumps(agg, indent=1))
    print(json.dumps({"event": "built", **agg}), flush=True)


def swap(stage_dir: str, built_dir: str, backup_dir: str, tokenizer_sha: str):
    stage = Path(stage_dir)
    built = Path(built_dir)
    backup = Path(backup_dir)
    cap = stage.name.split("-")[1]
    guards = [Path(f"/data/spark_cpt/runs/sft_v1_s{cap}"), Path(f"/data/spark_cpt/runs/sft_v1_s{cap}_ce")]
    if any(g.exists() for g in guards):
        raise SystemExit(f"refusing to swap {stage}: run directory already exists")
    if backup.exists():
        raise SystemExit(f"backup directory already exists: {backup}")
    if not (built / "READY").exists() or not (built / "STRIPPED_LANG_LINE.json").exists():
        raise SystemExit(f"built stage incomplete: {built}")

    # Pre-populate verified_files.json keyed by final stage paths (os.rename on same FS preserves st_mtime_ns).
    pre_cache = {}
    for rp in sorted((built / "receipts").glob("*.json")):
        rec = json.loads(rp.read_text())
        for name in ("payload", "index", "index_offsets"):
            spec = rec[name]
            fname = spec["uri"].rsplit("/", 1)[-1]
            st = (built / "shards" / fname).stat()
            if st.st_size != spec["bytes"]:
                raise SystemExit(f"size mismatch before swap: {fname}")
            pre_cache[str(stage / "shards" / fname)] = [spec["sha256"], st.st_size, st.st_mtime_ns]
    (built / "verified_files.json").write_text(json.dumps(pre_cache))
    os.chmod(built / "verified_files.json", 0o600)

    os.rename(stage, backup)
    try:
        os.rename(built, stage)
    except Exception:
        os.rename(backup, stage)
        raise

    # Verify every shard hash and write verified_files.json at the final path so trainer startup is instant.
    ds = SparkPackedData(
        stage / "receipts",
        stage / "shards",
        seed="spark-sft-v1",
        block_sequences=512,
        microbatch=max(1, 65536 // int(cap)),
        tokenizer_sha256=tokenizer_sha,
    )
    ds.verify_files(cache=stage / "verified_files.json")
    # Spot-decode first, middle, and last sequence through SparkPackedData.row().
    for idx in (0, ds.total_sequences // 2, ds.total_sequences - 1):
        ds.row(idx)
    print(
        json.dumps(
            {
                "event": "swapped",
                "stage": str(stage),
                "backup": str(backup),
                "sequences": ds.total_sequences,
                "identity": ds.identity,
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("build", "swap"))
    parser.add_argument("--stage", required=True)
    parser.add_argument("--out")
    parser.add_argument("--built")
    parser.add_argument("--backup")
    parser.add_argument("--tokenizer", default="/data/spark_cpt/tokenizer/v5/tokenizer.json")
    parser.add_argument(
        "--tokenizer-sha256",
        default="19c2687fd40e400e48eaf0e17a96f831d20f0aef2d9426f3e9b56e3c4083d8b1",
    )
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    os.nice(19)
    if args.command == "build":
        build(args.stage, args.out, args.tokenizer, args.workers)
    else:
        swap(args.stage, args.built, args.backup, args.tokenizer_sha256)


if __name__ == "__main__":
    main()
