"""Run ``spark_cpt.i5_recheck`` over the translated SFT shards on one CPU VM, then count
the rendered SFT tokens of the result with ``spark_cpt.sft_render`` (no rows written), one
process per source (effort cutoffs are per source, so the sum equals one joint run).

Reads ``<bodhan>/translated/`` (SFT source shard directories only), writes
``<bodhan>/<prefix>/{train,heldout,dropped,stats,render}/``, ``SUMMARY.json``,
``RENDER.json`` and ``markers/DONE.json``, and terminates. Nothing runs on the pods.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import boto3

from spark_cpt.i5_recheck import SFT_SOURCES
from spark_cpt.launch_sft_cpu import ACCOUNT, BUCKET, FAMILIES, RUN

REPO = Path(__file__).resolve().parents[1]
EXTERNAL = Path.home() / "ci1-external" / "spark_cpt"
BODHAN = "spark-cpt/bodhan-i5-20261122"
FILES = ["spark_cpt/i5_recheck.py", "spark_cpt/i5_translate.py", "spark_cpt/translate_bakeoff.py",
         "spark_cpt/sft_render.py", "spark_cpt/identity_filter.py"]
ASSETS = {"assets/spark_stock.jinja": EXTERNAL / "chat_template" / "spark_stock.jinja",
          "assets/tokenizer.json": EXTERNAL / "tokenizer" / "selected" / "tokenizer.json"}

BOOTSTRAP = """#!/bin/bash
exec > /var/log/recheck.log 2>&1
set -x
shutdown -h +MINUTES
SRC=s3://BUCKET/BODHAN/translated
OUT=s3://BUCKET/PREFIX
finish() { aws s3 cp /var/log/recheck.log $OUT/logs/bootstrap.log --only-show-errors
  echo "{\\"exit\\":$1,\\"stage\\":\\"$2\\",\\"unix\\":$(date +%s)}" | aws s3 cp - $OUT/markers/DONE.json; shutdown -h now; exit; }
dnf install -y -q python3.11 python3.11-pip
mkdir -p /opt/rc /data/translated /data/out && cd /opt/rc
aws s3 cp $OUT/runtime/runtime.zip . --only-show-errors
echo "RUNTIME_SHA  runtime.zip" | sha256sum -c || finish 1 runtime_hash
python3.11 -m zipfile -e runtime.zip .
python3.11 -m pip install -q transformers==4.57.1 tokenizers==0.22.2 jinja2 || finish 1 pip
aws s3 sync $SRC /data/translated --only-show-errors --exclude "*" INCLUDES || finish 1 download
du -sh /data/translated; ls /data/translated | wc -l
python3.11 -u -m spark_cpt.i5_recheck --translated /data/translated --out /data/out --sources SOURCES --processes PROCESSES > /data/recheck.out 2>&1 || finish 1 recheck
aws s3 cp /data/recheck.out $OUT/logs/recheck.out --only-show-errors
rm -rf /data/translated
aws s3 sync /data/out $OUT --only-show-errors || finish 1 upload
mkdir -p /data/render
for s in $(echo SOURCES | tr , ' '); do
  ( python3.11 -u -m spark_cpt.sft_render /data/out/train/*-$s-*.jsonl --template assets/spark_stock.jinja \
      --tokenizer assets/tokenizer.json > /data/render/$s.json 2> /data/render/$s.err || echo $s >> /data/render/FAILED ) &
done
wait
aws s3 sync /data/render $OUT/render --only-show-errors
[ -e /data/render/FAILED ] && finish 1 render
python3.11 -c 'import json, glob, collections; t = collections.Counter()
for p in glob.glob("/data/render/*.json"): t.update(json.load(open(p)))
print(json.dumps(dict(sorted(t.items())), indent=1))' > /data/out/RENDER.json || finish 1 render_sum
aws s3 cp /data/out/RENDER.json $OUT/RENDER.json --only-show-errors
finish 0 done
"""


def runtime_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in [(f, REPO / f) for f in FILES] + list(ASSETS.items()):
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0)), path.read_bytes())
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", default=BODHAN + "/recheck2-20261126")
    parser.add_argument("--tag", default="spark-i5-recheck2-20261126")
    parser.add_argument("--sources", default=",".join(SFT_SOURCES))
    parser.add_argument("--hours", type=float, default=5)
    parser.add_argument("--size", default="16xlarge")
    parser.add_argument("--processes", type=int, default=60)
    parser.add_argument("--disk-gb", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    payload = runtime_zip(); runtime_sha = hashlib.sha256(payload).hexdigest()
    script = BOOTSTRAP
    includes = " ".join(f'--include "*-{source}-*"' for source in args.sources.split(","))
    for key, value in {"MINUTES": str(int(args.hours * 60)), "BUCKET": BUCKET, "BODHAN": BODHAN,
                       "PREFIX": args.prefix, "RUNTIME_SHA": runtime_sha, "PROCESSES": str(args.processes),
                       "INCLUDES": includes, "SOURCES": args.sources}.items():
        script = script.replace(key, value)
    print(script if args.dry_run else json.dumps({"runtime_sha256": runtime_sha}))
    if args.dry_run:
        return
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    if session.client("sts").get_caller_identity()["Account"] != ACCOUNT:
        raise SystemExit("wrong AWS account")
    s3, ec2, iam = session.client("s3"), session.client("ec2"), session.client("iam")
    scheduler = session.client("scheduler")
    s3.put_object(Bucket=BUCKET, Key=args.prefix + "/runtime/runtime.zip", Body=payload)
    iam.put_role_policy(RoleName=RUN + "-worker", PolicyName=args.tag + "-access", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
             "Resource": f"arn:aws:s3:::{BUCKET}/{args.prefix}/*"},
            {"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": f"arn:aws:s3:::{BUCKET}/{BODHAN}/translated/*"},
            {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": f"arn:aws:s3:::{BUCKET}",
             "Condition": {"StringLike": {"s3:prefix": [f"{BODHAN}/translated/*", f"{args.prefix}/*"]}}}]}))
    time.sleep(10)
    tags = [{"Key": "Name", "Value": args.tag}, {"Key": "Run", "Value": RUN},
            {"Key": "Project", "Value": "SparkCPT"}, {"Key": "Task", "Value": "SparkI5Recheck"}]
    request = dict(ImageId="ami-0c230065b91270bc6", MinCount=1, MaxCount=1,
                   IamInstanceProfile={"Name": RUN + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                   MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                   NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": "subnet-0e349e2dc3231614a",
                                       "Groups": ["sg-0a326a8121f46eb6a"], "AssociatePublicIpAddress": True}],
                   BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": args.disk_gb, "VolumeType": "gp3",
                                         "DeleteOnTermination": True, "Encrypted": True}}],
                   TagSpecifications=[{"ResourceType": r, "Tags": tags} for r in ("instance", "volume", "network-interface")],
                   UserData=script)
    item = None
    for kind in (f"{family}.{args.size}" for family in FAMILIES):
        try:
            item = ec2.run_instances(**request, InstanceType=kind, ClientToken=args.tag + "-" + kind)["Instances"][0]
            break
        except ec2.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] not in ("InsufficientInstanceCapacity", "Unsupported", "VcpuLimitExceeded"):
                raise
            print(kind, exc.response["Error"]["Code"], flush=True)
    if item is None:
        raise SystemExit("no capacity")
    deadline = datetime.fromtimestamp(time.time() + args.hours * 3600 + 600, timezone.utc)
    iam.put_role_policy(RoleName=RUN + "-deadline", PolicyName=args.tag + "-deadline", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "ec2:TerminateInstances",
        "Resource": [f"arn:aws:ec2:us-east-1:{ACCOUNT}:instance/{item['InstanceId']}"]}]}))
    scheduler.create_schedule(Name=args.tag + "-stop", ScheduleExpression="at(" + deadline.strftime("%Y-%m-%dT%H:%M:%S") + ")",
        ScheduleExpressionTimezone="UTC", FlexibleTimeWindow={"Mode": "OFF"}, ActionAfterCompletion="DELETE",
        Target={"Arn": "arn:aws:scheduler:::aws-sdk:ec2:terminateInstances",
                "RoleArn": f"arn:aws:iam::{ACCOUNT}:role/{RUN}-deadline",
                "Input": json.dumps({"InstanceIds": [item["InstanceId"]]}),
                "RetryPolicy": {"MaximumEventAgeInSeconds": 3600, "MaximumRetryAttempts": 10}})
    print(json.dumps({"id": item["InstanceId"], "type": kind, "schedule": args.tag + "-stop",
                      "deadline_utc": deadline.isoformat()}, indent=1))


if __name__ == "__main__":
    main()
