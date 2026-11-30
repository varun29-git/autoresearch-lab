"""Build the fixed held-out evaluation set for Spark CPT from reserved raw S3 partitions.

``plan`` (needs S3 credentials) picks the smallest parquet partition of each
source and writes ``reserved_keys.json``; those objects are evaluation-only and
must be excluded from CPT data. ``build`` reads the reserved partitions from a
local mirror and writes ``eval_set.jsonl``. Each document is cut so that stock
Spark spells it in at most ``--max-spark-tokens`` tokens; every tokenizer then
scores the identical text, so bits per byte compare exactly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

BUCKET = "nemotron-training-data-us-east-1"
LANGUAGES = (("hi", "hin", "Deva"), ("mr", "mar", "Deva"), ("bn", "ben", "Beng"), ("gu", "guj", "Gujr"),
             ("ta", "tam", "Taml"), ("te", "tel", "Telu"), ("kn", "kan", "Knda"))
TEXT_COLUMNS = ("text", "content")


def specs():
    out = [("en", "web", "datasets/nemotron-cc-hq", 150),
           ("en", "code", "datasets/nemotron-code-v2/synthetic-rewriting", 80),
           ("en", "math", "datasets/nemotron-cc-math-v1/4plus", 80)]
    for lang, code3, script in LANGUAGES:
        out.append((lang, "native", f"datasets/sangraha/verified/{code3}", 100))
        out.append((lang, "translated", f"datasets/nemotron-indic-cc-v1/{lang}-{script}-IN", 50))
        out.append((lang, "romanized", f"datasets/nemotron-indic-cc-v1/{lang}-Latn-IN", 40))
    return out


def plan(args):
    import boto3

    pages = boto3.client("s3", region_name="us-east-1").get_paginator("list_objects_v2")
    entries = []
    for lang, domain, prefix, count in specs():
        files = [(obj["Size"], obj["Key"]) for page in pages.paginate(Bucket=BUCKET, Prefix=prefix + "/")
                 for obj in page.get("Contents", []) if obj["Key"].endswith(".parquet") and obj["Size"] > 0]
        if not files:
            raise RuntimeError(f"no parquet under {prefix}")
        size, key = min((f for f in files if f[0] >= args.min_bytes), default=max(files))
        entries.append({"language": lang, "domain": domain, "docs": count, "key": key, "bytes": size})
        print(f"{lang:3s} {domain:10s} {size / 1e6:8.1f} MB  {key}", flush=True)
    Path(args.output).write_text(json.dumps(entries, indent=1))


def cut(text, spark, max_chars, max_tokens):
    text = text[:max_chars]
    while True:
        if len(text) < max_chars or text[-1].isspace():
            candidate = text
        else:
            space = text.rfind(" ", int(len(text) * 0.8))
            candidate = text[:space] if space > 0 else text
        if len(spark.encode(candidate, add_special_tokens=False).ids) <= max_tokens:
            return candidate
        text = candidate[: int(len(candidate) * 0.8)]


def build(args):
    spark = Tokenizer.from_file(args.spark_tokenizer)
    entries = json.loads(Path(args.reserved).read_text())
    out = Path(args.output)
    with open(out, "w", encoding="utf-8") as sink:
        for entry in entries:
            parquet = pq.ParquetFile(Path(args.local_root) / entry["key"])
            names = parquet.schema_arrow.names
            column = next((c for c in TEXT_COLUMNS if c in names), None)
            if column is None:
                raise RuntimeError(f"{entry['key']} has columns {names}")
            taken = row = 0
            for batch in parquet.iter_batches(batch_size=64, columns=[column]):
                for text in batch.column(0).to_pylist():
                    row += 1
                    if not isinstance(text, str) or len(text.strip()) < args.min_chars:
                        continue
                    kept = cut(text, spark, args.max_chars, args.max_spark_tokens)
                    sink.write(json.dumps({"language": entry["language"], "domain": entry["domain"],
                                           "key": entry["key"], "row": row - 1, "complete": kept == text,
                                           "text": kept}, ensure_ascii=False) + "\n")
                    taken += 1
                    if taken == entry["docs"]:
                        break
                if taken == entry["docs"]:
                    break
            print(f"{entry['language']:3s} {entry['domain']:10s} {taken:4d} docs from {entry['key']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--output", required=True)
    p.add_argument("--min-bytes", type=int, default=2_000_000)
    b = sub.add_parser("build")
    b.add_argument("--reserved", required=True)
    b.add_argument("--local-root", required=True)
    b.add_argument("--spark-tokenizer", required=True)
    b.add_argument("--output", required=True)
    b.add_argument("--max-chars", type=int, default=6000)
    b.add_argument("--max-spark-tokens", type=int, default=4000)
    b.add_argument("--min-chars", type=int, default=300)
    args = parser.parse_args()
    plan(args) if args.command == "plan" else build(args)


if __name__ == "__main__":
    main()
