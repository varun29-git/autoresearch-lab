"""Launch the Terminus benchmark matrix on A10G evaluation VMs.

The scheduler keeps at most ``--concurrency`` instances running and refills as
they terminate. It never launches H100 and never trains. Results land under
``s3://ci-sias-indic-pipeline/<prefix>/<tag>/out/``.
"""
from __future__ import annotations

import argparse
import json
import time

from math500_turbo.launch import session
from repaired_opd_score import launch_repaired as R
from repaired_opd_score.benchmark_matrix import specifications, summary


def _running(ec2, prefix):
    response = ec2.describe_instances(Filters=[
        {"Name": "tag:purpose",
         "Values": ["user-authorized repaired-OPD vLLM scoring; AWS A10G only"]},
        {"Name": "instance-state-name", "Values": ["pending", "running"]},
    ])
    found = set()
    for reservation in response["Reservations"]:
        for instance in reservation["Instances"]:
            tags = {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}
            if tags.get("ci1-repaired-prefix", "").startswith(prefix):
                found.add(instance["InstanceId"])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", default="scratch/terminus-bench-20261209")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--tier", type=int, default=1)
    parser.add_argument("--only", help="comma-separated tags")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    R.OUT_PREFIX = args.prefix
    specs = specifications(max_tier=args.tier)
    if args.only:
        wanted = set(args.only.split(","))
        specs = [spec for spec in specs if spec["tag"] in wanted]
    if args.dry_run:
        print(json.dumps(summary(specs), indent=2))
        return

    aws = session()
    s3, s3src, ec2 = aws.client("s3"), aws.client("s3"), aws.client("ec2")
    code_keys, plugin_key = R.prepare(s3, s3src)
    pending = list(specs)
    active = []
    launched = []
    while pending or active:
        while pending and len(active) < args.concurrency:
            spec = pending.pop(0)
            try:
                record = R.launch(spec, s3, s3src, ec2, code_keys[spec["cap"]],
                                  plugin_key, "scratch/eval-hf-token")
                active.append(record)
                launched.append(record)
                print(json.dumps({"launched": record}), flush=True)
            except Exception as error:
                print(json.dumps({"failed": spec["tag"], "error": str(error)}), flush=True)
        if not active:
            break
        time.sleep(60)
        running = _running(ec2, args.prefix)
        active = [record for record in active if record["instance_id"] in running]
        print(json.dumps({"active": len(active), "pending": len(pending)}), flush=True)
    print(json.dumps({"launched": len(launched)}, indent=2))


if __name__ == "__main__":
    main()
