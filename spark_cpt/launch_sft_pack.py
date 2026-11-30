"""Pack the rendered SFT rows into trainer shards on one CPU VM.

Reads the rendered rows listed in ``--inputs`` (S3 keys under the render prefixes),
packs them with ``sft_pack`` and ``--mix``, and writes ``plan.json`` plus one
``stage-<cap>/{shards,receipts,READY}`` per length stage to ``<prefix>/pack/``. The VM
terminates when the pack is uploaded or a stage fails. Nothing runs on the training pods.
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

from spark_cpt.launch_sft_cpu import ACCOUNT, BUCKET, FAMILIES, RUN
from spark_cpt.launch_sft_render import ASSETS

REPO = Path(__file__).resolve().parents[1]
FILES = ["spark_cpt/sft_pack.py", "spark_cpt/data.py"]
USER_DATA_LIMIT = 16384

BOOTSTRAP = r"""#!/bin/bash
exec > /var/log/pack.log 2>&1
shutdown -h +MINUTES
OUT=s3://BUCKET/PREFIX
finish() { aws s3 cp /var/log/pack.log $OUT/logs/bootstrap.log --only-show-errors
  echo "{\"exit\":$1,\"stage\":\"$2\",\"unix\":$(date +%s)}" | aws s3 cp - $OUT/markers/DONE.json; shutdown -h now; exit; }
dnf install -y -q python3.11 python3.11-pip
mkdir -p /opt/p /data/in /data/out && cd /opt/p
aws s3 cp $OUT/runtime/runtime.zip . --only-show-errors
echo "RUNTIME_SHA  runtime.zip" | sha256sum -c || finish 1 runtime_hash
python3.11 -m zipfile -e runtime.zip .
python3.11 -m pip install -q numpy orjson || finish 1 pip
aws configure set default.s3.max_concurrent_requests 32
(while true; do sleep 300; { date -u; echo "inputs $(ls /data/in | wc -l) of $(wc -l < /opt/p/inputs.txt)";
  echo "shards $(find /data/out -name '*.uint16' 2>/dev/null | wc -l)"; df -h /data | tail -1; free -g | head -2; } > /data/progress.txt
  aws s3 cp /data/progress.txt $OUT/logs/progress.txt --only-show-errors
  aws s3 cp /var/log/pack.log $OUT/logs/bootstrap.log --only-show-errors; done) &
echo "STAGE download $(date -u +%FT%TZ)"
python3.11 - <<'PY' || finish 1 inputs
keys = [k for k in open("/opt/p/inputs.txt").read().split() if k]
names = [k.removeprefix("spark-cpt/").replace("/", "__") for k in keys]
assert len(set(names)) == len(names)
open("/opt/p/pairs.txt", "w").write("".join(f"{k} {n}\n" for k, n in zip(keys, names)))
open("/opt/p/local.txt", "w").write("".join(f"/data/in/{n}\n" for n in names))
PY
xargs -P 24 -L 1 sh -c 'aws s3 cp "s3://BUCKET/$0" "/data/in/$1" --only-show-errors || echo "$0" >> /data/FAILED_DOWNLOADS' < /opt/p/pairs.txt
[ -e /data/FAILED_DOWNLOADS ] && { aws s3 cp /data/FAILED_DOWNLOADS $OUT/logs/FAILED_DOWNLOADS --only-show-errors; finish 1 download; }
[ "$(ls /data/in | wc -l)" = "$(wc -l < /opt/p/inputs.txt)" ] || finish 1 download_count
echo "STAGE pack $(date -u +%FT%TZ)"
python3.11 -m spark_cpt.sft_pack $(cat /opt/p/local.txt) --out /data/out --tokenizer assets/tokenizer.json \
  --mix MIX.json --seed SEED --stages STAGES --workers PROCESSES > /data/PLAN.out 2> /data/PACK.err || {
  aws s3 cp /data/PACK.err $OUT/logs/PACK.err --only-show-errors; finish 1 pack; }
aws s3 cp /data/PLAN.out $OUT/logs/PLAN.out --only-show-errors
echo "STAGE upload $(date -u +%FT%TZ)"
rm -rf /data/in
for stage in /data/out/stage-*; do
  aws s3 cp $stage $OUT/pack/$(basename $stage) --recursive --only-show-errors || finish 1 upload
done
aws s3 cp /data/out/plan.json $OUT/pack/plan.json --only-show-errors || finish 1 upload
echo "STAGE done $(date -u +%FT%TZ)"
finish 0 done
"""


def runtime_zip(mix, inputs):
    buffer = io.BytesIO()
    stamp = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo("spark_cpt/__init__.py", date_time=stamp), b"")
        for name in FILES:
            archive.writestr(zipfile.ZipInfo(name, date_time=stamp), (REPO / name).read_bytes())
        archive.writestr(zipfile.ZipInfo("assets/tokenizer.json", date_time=stamp),
                         ASSETS["assets/tokenizer.json"].read_bytes())
        archive.writestr(zipfile.ZipInfo("MIX.json", date_time=stamp), Path(mix).read_bytes())
        archive.writestr(zipfile.ZipInfo("inputs.txt", date_time=stamp), Path(inputs).read_bytes())
    return buffer.getvalue()


def script_for(prefix, runtime_sha, hours, processes, seed, stages):
    script = BOOTSTRAP
    for key, value in {"MINUTES": str(int(hours * 60)), "BUCKET": BUCKET, "PREFIX": prefix,
                       "RUNTIME_SHA": runtime_sha, "PROCESSES": str(processes), "SEED": seed,
                       "STAGES": stages}.items():
        if key in value:
            raise SystemExit(f"{key} appears inside its replacement")
        script = script.replace(key, value)
    if len(script.encode()) > USER_DATA_LIMIT:
        raise SystemExit(f"user data is {len(script.encode())} bytes")
    return script


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mix", required=True)
    parser.add_argument("--inputs", required=True, help="one S3 key of rendered rows per line")
    parser.add_argument("--prefix", default="spark-cpt/sft-pack-20261127")
    parser.add_argument("--tag", default="spark-sft-pack-20261127")
    parser.add_argument("--seed", default="spark-sft-v1")
    parser.add_argument("--stages", default="4096:0.1,8192:0.2,16384:0.3,32768:0.4")
    parser.add_argument("--hours", type=float, default=6)
    parser.add_argument("--size", default="32xlarge")
    parser.add_argument("--processes", type=int, default=120)
    parser.add_argument("--disk-gb", type=int, default=900)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    keys = [k for k in Path(args.inputs).read_text().split() if k]
    if not keys or any(not k.startswith("spark-cpt/sft-render-") for k in keys):
        raise SystemExit("inputs must be S3 keys under spark-cpt/sft-render-*")
    payload = runtime_zip(args.mix, args.inputs)
    runtime_sha = hashlib.sha256(payload).hexdigest()
    script = script_for(args.prefix, runtime_sha, args.hours, args.processes, args.seed, args.stages)
    if args.dry_run:
        print(script)
        return
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    if session.client("sts").get_caller_identity()["Account"] != ACCOUNT:
        raise SystemExit("wrong AWS account")
    running = session.client("ec2").describe_instances(Filters=[
        {"Name": "instance-state-name", "Values": ["pending", "running", "stopping", "shutting-down"]},
        {"Name": "tag:Name", "Values": [args.tag]}])
    busy = [item["InstanceId"] for page in running["Reservations"] for item in page["Instances"]]
    if busy:
        raise SystemExit(f"a pack instance is still up: {busy}")
    s3, ec2, iam = session.client("s3"), session.client("ec2"), session.client("iam")
    scheduler = session.client("scheduler")
    s3.put_object(Bucket=BUCKET, Key=args.prefix + "/runtime/runtime.zip", Body=payload)
    s3.put_object(Bucket=BUCKET, Key=args.prefix + "/MIX.json", Body=Path(args.mix).read_bytes())
    iam.put_role_policy(RoleName=RUN + "-worker", PolicyName=args.tag + "-access", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:GetObject"],
             "Resource": f"arn:aws:s3:::{BUCKET}/spark-cpt/sft-render-20261127*"},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
             "Resource": f"arn:aws:s3:::{BUCKET}/{args.prefix}/*"}]}))
    time.sleep(10)
    tags = [{"Key": "Name", "Value": args.tag}, {"Key": "Run", "Value": RUN},
            {"Key": "Project", "Value": "SparkCPT"}, {"Key": "Task", "Value": "SparkSFTPack"}]
    request = dict(ImageId="ami-0c230065b91270bc6", MinCount=1, MaxCount=1,
                   IamInstanceProfile={"Name": RUN + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                   MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                   NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": "subnet-0e349e2dc3231614a",
                                       "Groups": ["sg-0a326a8121f46eb6a"], "AssociatePublicIpAddress": True}],
                   BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": args.disk_gb, "VolumeType": "gp3",
                                         "Iops": 16000, "Throughput": 1000, "DeleteOnTermination": True, "Encrypted": True}}],
                   TagSpecifications=[{"ResourceType": r, "Tags": tags} for r in ("instance", "volume", "network-interface")])
    vcpus = {"32xlarge": 128, "24xlarge": 96, "16xlarge": 64}
    item = kind = None
    for size in (args.size, "24xlarge", "16xlarge"):
        processes = min(args.processes, vcpus[size] - 8)
        attempt = script_for(args.prefix, runtime_sha, args.hours, processes, args.seed, args.stages)
        for kind_name in (f"{family}.{size}" for family in FAMILIES):
            try:
                item = ec2.run_instances(**request, UserData=attempt, InstanceType=kind_name,
                                         ClientToken=args.tag + "-" + kind_name)["Instances"][0]
                kind = kind_name
                break
            except ec2.exceptions.ClientError as exc:
                if exc.response["Error"]["Code"] not in ("InsufficientInstanceCapacity", "Unsupported", "VcpuLimitExceeded"):
                    raise
                print(kind_name, exc.response["Error"]["Code"], flush=True)
        if item is not None:
            break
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
                      "deadline_utc": deadline.isoformat(), "prefix": args.prefix}, indent=1))


if __name__ == "__main__":
    main()
