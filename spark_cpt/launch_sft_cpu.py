"""Run the English SFT conversion (``spark_cpt.en_sft``) on one on-demand CPU VM.

The VM reads public Hugging Face datasets (with the account's read token from SSM),
writes records under ``s3://<bucket>/<prefix>/records/`` every few minutes and at the
end, then ``markers/DONE.json`` with the exit code, and terminates. It shuts itself
down at ``--hours``; an EventBridge schedule terminates it ten minutes later regardless.
Writes are limited to the prefix by an inline policy on the shared worker role.
Nothing runs on the training pods.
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

REPO = Path(__file__).resolve().parents[1]
BUCKET = "nemotron-training-data-us-east-1"
RUN = "ci1-retok-v2-20261107"
ACCOUNT = "023894314260"
FILES = ["spark_cpt/en_sft.py", "spark_cpt/i5_shards.py"]
FAMILIES = ("c7a", "c7i", "m7a", "c6a")

BOOTSTRAP = """#!/bin/bash
exec > /var/log/sft.log 2>&1
set -x
shutdown -h +MINUTES
S3=s3://BUCKET/PREFIX
dnf install -y -q python3.11 python3.11-pip
mkdir -p /opt/sft /data/records && cd /opt/sft
aws s3 cp $S3/runtime/runtime.zip . --only-show-errors
echo "RUNTIME_SHA  runtime.zip" | sha256sum -c || { echo '{"exit":"runtime hash"}' | aws s3 cp - $S3/markers/DONE.json; shutdown -h now; }
python3.11 -m zipfile -e runtime.zip .
python3.11 -m pip install -q huggingface_hub pyarrow boto3
export HF_TOKEN=$(aws ssm get-parameter --region us-east-1 --name /terminus/retokenization-v2/hf-token --with-decryption --query Parameter.Value --output text)
(while true; do sleep 300; aws s3 sync /data/records $S3/records --only-show-errors --exclude "*.tmp"
  aws s3 cp /data/convert.log $S3/logs/convert.log --only-show-errors; aws s3 cp /var/log/sft.log $S3/logs/bootstrap.log --only-show-errors; done) &
python3.11 -u -m spark_cpt.en_sft --out /data/records --processes PROCESSES > /data/convert.log 2>&1
rc=$?
aws s3 sync /data/records $S3/records --only-show-errors --exclude "*.tmp"
aws s3 cp /data/convert.log $S3/logs/convert.log --only-show-errors
aws s3 cp /var/log/sft.log $S3/logs/bootstrap.log --only-show-errors
echo "{\\"exit\\":$rc,\\"unix\\":$(date +%s)}" | aws s3 cp - $S3/markers/DONE.json
shutdown -h now
"""


def runtime_zip():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in FILES:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            archive.writestr(info, (REPO / name).read_bytes())
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", default="spark-cpt/sft-en-20261126")
    parser.add_argument("--tag", default="spark-sft-en-20261126")
    parser.add_argument("--hours", type=float, default=12)
    parser.add_argument("--size", default="16xlarge", help="instance size; the on-demand vCPU quota is shared with packing VMs")
    parser.add_argument("--processes", type=int, default=56)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    payload = runtime_zip(); runtime_sha = hashlib.sha256(payload).hexdigest()
    script = BOOTSTRAP
    for key, value in {"MINUTES": str(int(args.hours * 60)), "BUCKET": BUCKET, "PREFIX": args.prefix,
                       "RUNTIME_SHA": runtime_sha, "PROCESSES": str(args.processes)}.items():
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
    iam.put_role_policy(RoleName=RUN + "-worker", PolicyName=args.tag + "-write", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow",
        "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
        "Resource": f"arn:aws:s3:::{BUCKET}/{args.prefix}/*"}]}))
    time.sleep(10)
    tags = [{"Key": "Name", "Value": args.tag}, {"Key": "Run", "Value": RUN},
            {"Key": "Project", "Value": "SparkCPT"}, {"Key": "Task", "Value": "SparkSFTEnglishConversion"}]
    request = dict(ImageId="ami-0c230065b91270bc6", MinCount=1, MaxCount=1,
                   IamInstanceProfile={"Name": RUN + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                   MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                   NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": "subnet-0e349e2dc3231614a",
                                       "Groups": ["sg-0a326a8121f46eb6a"], "AssociatePublicIpAddress": True}],
                   BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": 400, "VolumeType": "gp3",
                                         "Iops": 6000, "Throughput": 500, "DeleteOnTermination": True,
                                         "Encrypted": True}}],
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
