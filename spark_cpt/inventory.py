"""Inventory raw parquet sources in S3: files, compressed bytes, rows, text bytes.

Text bytes come from each file's parquet footer (uncompressed size of the text
column chunk minus the 4-byte length prefix per row), so no data pages are read.
"""

from __future__ import annotations

import argparse
import io
import json
import struct
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

BUCKET = "nemotron-training-data-us-east-1"
TEXT_COLUMNS = ("text", "content")


def list_objects(client, prefix):
    pages = client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
    return [(o["Key"], o["Size"]) for page in pages for o in page.get("Contents", [])
            if o["Key"].endswith(".parquet")]


def footer(client, key, size):
    import pyarrow.parquet as pq

    tail = client.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={size - 8}-{size - 1}")["Body"].read()
    length = struct.unpack("<I", tail[:4])[0]
    if tail[4:] != b"PAR1":
        raise ValueError(f"{key}: not parquet")
    start = size - 8 - length
    body = client.get_object(Bucket=BUCKET, Key=key, Range=f"bytes={start}-{size - 1}")["Body"].read()
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + body))
    names = [meta.schema.column(i).name for i in range(meta.num_columns)]
    column = next((name for name in TEXT_COLUMNS if name in names), None)
    text_bytes = 0
    if column is not None:
        index = names.index(column)
        for group in range(meta.num_row_groups):
            chunk = meta.row_group(group).column(index)
            text_bytes += chunk.total_uncompressed_size
    return {"rows": meta.num_rows, "column": column, "columns": names,
            "text_bytes_upper": text_bytes - 4 * meta.num_rows if column else 0}


def main():
    import boto3

    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", action="append", default=["datasets/", "translations/"])
    parser.add_argument("--footers", action="store_true", help="read every parquet footer")
    parser.add_argument("--threads", type=int, default=48)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    client = boto3.client("s3", region_name="us-east-1")
    objects = []
    for prefix in dict.fromkeys(args.prefix):
        objects += list_objects(client, prefix)
    records = {key: {"size": size} for key, size in objects}
    if args.footers:
        def work(item):
            key, size = item
            try:
                return key, footer(client, key, size)
            except Exception as error:  # noqa: BLE001 - recorded per file
                return key, {"error": repr(error)}
        with ThreadPoolExecutor(args.threads) as pool:
            for done, (key, info) in enumerate(pool.map(work, objects), 1):
                records[key].update(info)
                if done % 500 == 0:
                    print(f"footers {done}/{len(objects)}", flush=True)
    groups = defaultdict(lambda: defaultdict(int))
    for key, info in records.items():
        parts = key.split("/")
        group = "/".join(parts[:-1])
        for field in ("size", "rows", "text_bytes_upper"):
            groups[group][field] += info.get(field, 0)
        groups[group]["files"] += 1
        groups[group]["errors"] += "error" in info
    with open(args.output, "w") as handle:
        json.dump({"files": records, "groups": groups}, handle)
    for group in sorted(groups):
        g = groups[group]
        print(f"{group:110s} files {g['files']:6d}  gz {g['size'] / 1e9:8.2f}GB  "
              f"rows {g['rows'] / 1e6:9.2f}M  text {g['text_bytes_upper'] / 1e9:9.2f}GB  err {g['errors']}")


if __name__ == "__main__":
    main()
