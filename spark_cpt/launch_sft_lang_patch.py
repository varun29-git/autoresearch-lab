"""Build language-target loss masks for packed SFT stages on one CPU VM.

Downloads each stage of the pack from S3, runs ``sft_lang_patch.py build`` (decisions,
stats, examples, patched index files and receipts), and uploads one ``patch.tar.gz`` per
stage to ``<prefix>/stage-<cap>/``, in the order given, so the earliest stage is ready
first. The VM terminates when done. The swap onto the training pods is a separate, light
step (``sft_lang_patch.py swap``); nothing here touches the pods.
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
PATCHER = Path.home() / "ci1-external" / "spark_cpt" / "k8s" / "sft_lang_patch.py"

BOOTSTRAP = r"""#!/bin/bash
exec > /var/log/langpatch.log 2>&1
shutdown -h +MINUTES
OUT=s3://BUCKET/PREFIX
log() { aws s3 cp /var/log/langpatch.log $OUT/logs/bootstrap.log --only-show-errors; }
finish() { log; echo "{\"exit\":$1,\"stage\":\"$2\",\"unix\":$(date +%s)}" | aws s3 cp - $OUT/markers/DONE.json; shutdown -h now; exit; }
dnf install -y -q python3.11 python3.11-pip
mkdir -p /opt/p /data && cd /opt/p
aws s3 cp $OUT/runtime/runtime.zip . --only-show-errors
echo "RUNTIME_SHA  runtime.zip" | sha256sum -c || finish 1 runtime_hash
python3.11 -m zipfile -e runtime.zip .
python3.11 -m pip install -q numpy tokenizers==0.22.2 || finish 1 pip
aws configure set default.s3.max_concurrent_requests 64
nproc; free -g | head -2; log
for cap in STAGES; do
  echo "STAGE $cap download $(date -u +%FT%TZ)"
  aws s3 cp s3://BUCKET/PACK/stage-$cap /data/stage-$cap --recursive --only-show-errors || finish 1 download_$cap
  echo "STAGE $cap build $(date -u +%FT%TZ)"; log
  TOKENIZER=/opt/p/assets/tokenizer.json PYTHONPATH=/opt/p python3.11 /opt/p/sft_lang_patch.py build \
    /data/stage-$cap /data/patch-$cap || finish 1 build_$cap
  for f in stats.json examples.json BUILT.json; do aws s3 cp /data/patch-$cap/$f $OUT/stage-$cap/$f --only-show-errors; done
  tar -C /data/patch-$cap -czf /data/patch-$cap.tar.gz shards receipts BUILT.json || finish 1 tar_$cap
  aws s3 cp /data/patch-$cap.tar.gz $OUT/stage-$cap/patch.tar.gz --only-show-errors || finish 1 upload_$cap
  sha256sum /data/patch-$cap.tar.gz | aws s3 cp - $OUT/stage-$cap/patch.tar.gz.sha256
  rm -rf /data/stage-$cap; echo "STAGE $cap done $(date -u +%FT%TZ)"; log
done
finish 0 done
"""


def runtime_zip():
    buffer = io.BytesIO()
    stamp = (2026, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo("sft_lang_patch.py", date_time=stamp), PATCHER.read_bytes())
        archive.writestr(zipfile.ZipInfo("target_language.py", date_time=stamp),
                         (REPO / "spark_cpt" / "target_language.py").read_bytes())
        archive.writestr(zipfile.ZipInfo("assets/tokenizer.json", date_time=stamp),
                         ASSETS["assets/tokenizer.json"].read_bytes())
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pack", default="spark-cpt/sft-pack-20261127/pack")
    parser.add_argument("--prefix", default="spark-cpt/sft-langpatch-20261128")
    parser.add_argument("--tag", default="spark-sft-langpatch-20261128")
    parser.add_argument("--stages", default="8192 16384 32768")
    parser.add_argument("--hours", type=float, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    payload = runtime_zip()
    script = BOOTSTRAP
    for key, value in {"MINUTES": str(int(args.hours * 60)), "BUCKET": BUCKET, "PREFIX": args.prefix,
                       "PACK": args.pack, "RUNTIME_SHA": hashlib.sha256(payload).hexdigest(),
                       "STAGES": args.stages}.items():
        script = script.replace(key, value)
    if args.dry_run:
        print(script)
        return
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    if session.client("sts").get_caller_identity()["Account"] != ACCOUNT:
        raise SystemExit("wrong AWS account")
    s3, ec2, iam = session.client("s3"), session.client("ec2"), session.client("iam")
    s3.put_object(Bucket=BUCKET, Key=args.prefix + "/runtime/runtime.zip", Body=payload)
    iam.put_role_policy(RoleName=RUN + "-worker", PolicyName=args.tag + "-access", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [
            {"Effect": "Allow", "Action": ["s3:GetObject"], "Resource": f"arn:aws:s3:::{BUCKET}/{args.pack}/*"},
            {"Effect": "Allow", "Action": ["s3:ListBucket"], "Resource": f"arn:aws:s3:::{BUCKET}",
             "Condition": {"StringLike": {"s3:prefix": [f"{args.pack}/*"]}}},
            {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:AbortMultipartUpload"],
             "Resource": f"arn:aws:s3:::{BUCKET}/{args.prefix}/*"}]}))
    time.sleep(10)
    tags = [{"Key": "Name", "Value": args.tag}, {"Key": "Run", "Value": RUN},
            {"Key": "Project", "Value": "SparkCPT"}, {"Key": "Task", "Value": "SparkSFTLangPatch"}]
    request = dict(ImageId="ami-0c230065b91270bc6", MinCount=1, MaxCount=1, UserData=script,
                   IamInstanceProfile={"Name": RUN + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                   MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                   NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": "subnet-0e349e2dc3231614a",
                                       "Groups": ["sg-0a326a8121f46eb6a"], "AssociatePublicIpAddress": True}],
                   BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": 300, "VolumeType": "gp3",
                                         "Iops": 16000, "Throughput": 1000, "DeleteOnTermination": True, "Encrypted": True}}],
                   TagSpecifications=[{"ResourceType": r, "Tags": tags} for r in ("instance", "volume", "network-interface")])
    item = kind = None
    for kind_name in [f"{family}.{size}" for size in ("32xlarge", "24xlarge", "16xlarge") for family in FAMILIES]:
        try:
            item = ec2.run_instances(**request, InstanceType=kind_name)["Instances"][0]
            kind = kind_name
            break
        except ec2.exceptions.ClientError as exc:
            if exc.response["Error"]["Code"] not in ("InsufficientInstanceCapacity", "Unsupported", "VcpuLimitExceeded"):
                raise
            print(kind_name, exc.response["Error"]["Code"], flush=True)
    if item is None:
        raise SystemExit("no capacity")
    deadline = datetime.fromtimestamp(time.time() + args.hours * 3600 + 600, timezone.utc)
    print(json.dumps({"id": item["InstanceId"], "type": kind, "deadline_utc": deadline.isoformat(),
                      "prefix": args.prefix}, indent=1))


if __name__ == "__main__":
    main()
