"""Download clean A/B artifacts without mixing them with legacy results."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import tarfile
import time

import botocore.exceptions

import boto3

BUCKET = "ci-sias-indic-pipeline"
PREFIX = "scratch/repaired-opd-ab-20261207"
HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "fetched_clean")
    args = parser.parse_args()
    client = boto3.Session(profile_name="codex-deploy", region_name="us-east-1").client("s3")
    keys = []
    token = None
    while True:
        params = {"Bucket": BUCKET, "Prefix": PREFIX + "/"}
        if token:
            params["ContinuationToken"] = token
        response = client.list_objects_v2(**params)
        keys.extend(item["Key"] for item in response.get("Contents", []))
        if not response.get("IsTruncated"):
            break
        token = response["NextContinuationToken"]
    for key in keys:
        relative = key[len(PREFIX) + 1:]
        parts = relative.split("/")
        if len(parts) == 1 and parts[0] in {"code-16384.tar.gz", "code-32768.tar.gz"}:
            continue
        if len(parts) == 2:
            tag, name = parts
        elif len(parts) == 3 and parts[1] == "out":
            tag, name = parts[0], parts[2]
        else:
            continue
        if name not in {"results.tar.gz", "done.json", "final.json", "runner.log", "runner.sh"}:
            continue
        target = args.out / tag / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if name == "final.json" and target.exists():
            # The archive already contains a validated final; do not replace it
            # with a partially downloaded object during a later fetch.
            continue
        blob = None
        for attempt in range(5):
            try:
                blob = client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
                break
            except (botocore.exceptions.ResponseStreamingError,
                    botocore.exceptions.ConnectionClosedError) as error:
                if attempt == 4:
                    print(f"download failed after retries: {key}: {error}")
                    continue
                time.sleep(2 ** attempt)
        if blob is None:
            continue
        target.write_bytes(blob)
        if name == "results.tar.gz" and target.stat().st_size:
            extracted = target.parent / "results"
            staging = target.parent / f"results.extracting.{os.getpid()}"
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True, exist_ok=True)
            try:
                with tarfile.open(target) as archive:
                    for member in archive.getmembers():
                        resolved = (staging / member.name).resolve()
                        if staging.resolve() not in resolved.parents:
                            raise tarfile.TarError(f"unsafe path: {member.name}")
                    archive.extractall(staging)
                if extracted.exists():
                    shutil.rmtree(extracted, ignore_errors=True)
                staging.replace(extracted)
            except (tarfile.TarError, FileNotFoundError) as error:
                print(f"{tag}: not extractable ({error})")
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    print(f"downloaded clean artifacts into {args.out}")


if __name__ == "__main__":
    main()
