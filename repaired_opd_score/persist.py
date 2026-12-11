"""Mirror all campaign artifacts to a durable S3 prefix and record a manifest.

The VMs upload into ``scratch/repaired-opd-antidoom-20261207``. This script
server-side copies every object into ``eval-artifacts/repaired-opd-antidoom-20261207``
so no evaluation record depends on the scratch prefix or on a live instance.
Safe to run repeatedly: only changed objects are copied.
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import boto3

BUCKET = "ci-sias-indic-pipeline"
SRC = "scratch/repaired-opd-antidoom-20261207/"
DST = "eval-artifacts/repaired-opd-antidoom-20261207/"
HERE = Path(__file__).resolve().parent


def main() -> None:
    s3 = boto3.Session(profile_name="codex-deploy", region_name="us-east-1").client("s3")
    source, destination = {}, {}
    for prefix, target in ((SRC, source), (DST, destination)):
        token = None
        while True:
            args = {"Bucket": BUCKET, "Prefix": prefix}
            if token:
                args["ContinuationToken"] = token
            response = s3.list_objects_v2(**args)
            for item in response.get("Contents", []):
                target[item["Key"][len(prefix):]] = {
                    "size": item["Size"], "etag": item["ETag"].strip('"'),
                    "modified": item["LastModified"].isoformat(),
                }
            if not response.get("IsTruncated"):
                break
            token = response["NextContinuationToken"]

    copied = []
    for key, meta in sorted(source.items()):
        current = destination.get(key)
        if current and current["size"] == meta["size"] and current["etag"] == meta["etag"]:
            continue
        s3.copy_object(Bucket=BUCKET, Key=DST + key,
                       CopySource={"Bucket": BUCKET, "Key": SRC + key})
        copied.append(key)
    manifest = {
        "source": f"s3://{BUCKET}/{SRC}",
        "durable": f"s3://{BUCKET}/{DST}",
        "saved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "objects": source,
        "newly_copied": copied,
    }
    blob = json.dumps(manifest, indent=2, sort_keys=True).encode()
    s3.put_object(Bucket=BUCKET, Key=DST + "manifest.json", Body=blob)
    (HERE / "persist-manifest.json").write_bytes(blob)
    print(json.dumps({"mirrored": len(source), "newly_copied": copied,
                      "bytes": sum(item["size"] for item in source.values())}))


if __name__ == "__main__":
    main()
