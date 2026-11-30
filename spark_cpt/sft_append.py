"""Pack extra rendered SFT rows as new shards for an SFT stage that has not started.

  sft_append.py ROWS.jsonl --stage-dir STAGE --cap 16384 --tag premise --weight 3 --out OUT \
      --tokenizer tokenizer.json --exclusions-sha256 SHA --first 453

Rows are packed by ``sft_pack.pack`` at one stage cap, so payload, index, offsets and
receipt follow the stage's format exactly. Shards are then renamed to continue the stage's
numbering (``--first``) and given their own stratum ``<lang>/sft/<tag>-<cap>``: the trainer's
mixture interleaves strata in proportion to their sequences, so the new rows are spread over
the whole stage instead of arriving as one run. The trainer reads every receipt in the stage
directory; it requires one sequence length, one tokenizer and one exclusion list, which are
checked here against the stage's existing receipts. Copy OUT/shards/* and OUT/receipts/*
into the stage before its run directory exists.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile

from spark_cpt.sft_pack import pack


def stage_contract(stage_dir):
    receipts = sorted((Path(stage_dir) / "receipts").glob("*.json"))
    if not receipts:
        raise SystemExit(f"no receipts in {stage_dir}")
    seen = {(r["sequence_length"], r["tokenizer_sha256"], r["exclusions_sha256"], r["payload"]["uri"].rsplit("/", 2)[0])
            for r in (json.loads(p.read_text()) for p in receipts)}
    if len(seen) != 1:
        raise SystemExit(f"stage receipts disagree: {sorted(seen)[:3]}")
    numbers = [int(p.stem) for p in receipts]
    return seen.pop(), max(numbers)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("rows", nargs="+")
    parser.add_argument("--stage-dir", required=True, help="the stage (receipts/ is read, never written)")
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--weight", type=float, default=1.0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--first", type=int, help="first shard number (default: after the stage's last)")
    args = parser.parse_args()

    (length, tokenizer_sha, exclusions_sha, uri_prefix), last = stage_contract(args.stage_dir)
    if length != args.cap:
        raise SystemExit(f"stage sequence length {length} != --cap {args.cap}")
    first = args.first or last + 1
    if first <= last:
        raise SystemExit(f"--first {first} would overwrite shard {last}")
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    sources = {json.loads(line)["source"] for path in args.rows for line in open(path) if line.strip()}
    mix = {source: {"category": args.tag, "weight": args.weight} for source in sources}
    with tempfile.TemporaryDirectory() as tmp:
        from spark_cpt.data import file_sha
        if file_sha(args.tokenizer) != tokenizer_sha:
            raise SystemExit("tokenizer differs from the stage's")
        plan = pack(args.rows, tmp, stages=[(args.cap, 1.0)], tokenizer_sha256=tokenizer_sha,
                    exclusions_sha256=exclusions_sha, seed=f"spark-sft-v1/{args.tag}", shard_slots=1 << 24,
                    global_slots=2097152, mix=mix)
        built = Path(tmp) / f"stage-{args.cap}"
        (out / "shards").mkdir(parents=True)
        (out / "receipts").mkdir()
        written = []
        for k, path in enumerate(sorted((built / "receipts").glob("*.json"))):
            receipt = json.loads(path.read_text())
            number = first + k
            stem = f"part-{number:06d}"
            for name, suffix in (("payload", "uint16"), ("index", "segments.jsonl"), ("index_offsets", "offsets.uint64")):
                old = built / "shards" / receipt[name]["uri"].rsplit("/", 1)[-1]
                new = out / "shards" / f"{stem}.{suffix}"
                shutil.copyfile(old, new)
                receipt[name]["uri"] = f"{uri_prefix}/shards/{new.name}"
            lang = receipt["leaf"].split("/")[0]
            receipt["stratum"] = f"{lang}/sft/{args.tag}-{args.cap}"
            receipt["appended"] = {"tag": args.tag, "weight": args.weight, "plan_sha256": receipt["plan_sha256"]}
            (out / "receipts" / f"{number:06d}.json").write_text(json.dumps(receipt, indent=1))
            written.append({"number": number, "lang": lang, "sequences": receipt["sequences"],
                            "content_tokens": receipt["content_tokens"], "valid_targets": receipt["valid_targets"]})
        (out / "plan.json").write_text(json.dumps(plan, indent=1))
    summary = {"first": first, "shards": len(written), "sequences": sum(w["sequences"] for w in written),
               "content_tokens": sum(w["content_tokens"] for w in written),
               "valid_targets": sum(w["valid_targets"] for w in written), "by_shard": written}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "by_shard"}, indent=1))


if __name__ == "__main__":
    main()
