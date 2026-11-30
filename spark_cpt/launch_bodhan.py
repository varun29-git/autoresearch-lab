"""Launch Bodhan I5 translation workers on AWS L40S (g6e.xlarge, on demand).

Each worker installs vLLM on the Deep Learning Base GPU AMI, reads the Hugging
Face token from SSM, runs spark_cpt.i5_translate as worker k of N, and uploads
its log every minute. With --hours 0 it retries until its shards are translated
and only then powers off. A positive --hours also powers off at that deadline.

    python3 -m spark_cpt.launch_bodhan --input smoke/shards --output smoke/fp8 --workers 1 --hours 2
    python3 -m spark_cpt.launch_bodhan --build-wave w1 --hours 6

--build-wave instead starts one c7i.16xlarge that runs spark_cpt.i5_shards.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import boto3

BUCKET = "nemotron-training-data-us-east-1"
ROLE = "ci1-retok-v2-20261107"
AMI = "ami-020971c2de8d4cbca"
SG = "sg-05ef13d06a16a4c2b"
SUBNETS = ("subnet-0e349e2dc3231614a", "subnet-0ba5bb2cbcc58e3f6", "subnet-0c53608a624bc6376", "subnet-02f0d96f050eec254")
HERE = Path(__file__).resolve().parent

USER_DATA = r"""#!/bin/bash
set -Eeuo pipefail
exec > >(tee /var/log/i5.log) 2>&1
export AWS_DEFAULT_REGION=us-east-1 HOME=/root PATH=/root/.local/bin:$PATH
command -v aws || (apt-get update -qq && apt-get install -y -qq awscli)
ROOT=s3://BUCKET/PREFIX
finish() { aws s3 cp /var/log/i5.log $ROOT/logs/OUTNAME-wWORKER.log --only-show-errors || true; ENDING }
trap finish EXIT
DEADLINE
( while sleep 60; do aws s3 cp /var/log/i5.log $ROOT/logs/OUTNAME-wWORKER.log --only-show-errors || true; done ) &
nvidia-smi --query-gpu=name,memory.total --format=csv
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv -q -p 3.12 /opt/v
VIRTUAL_ENV=/opt/v uv pip install -q vllm boto3
mkdir -p /opt/rt/spark_cpt && cd /opt/rt
export HF_TOKEN=$(aws ssm get-parameter --name /terminus/retokenization-v2/hf-token --with-decryption --query Parameter.Value --output text)
/opt/v/bin/python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"
LOOP
  aws s3 cp $ROOT/runtime/i5_translate.py spark_cpt/ --only-show-errors || true
  aws s3 cp $ROOT/runtime/translate_bakeoff.py spark_cpt/ --only-show-errors || true
  /opt/v/bin/python -u -m spark_cpt.i5_translate --input $ROOT/INPUT --output $ROOT/OUTPUT \
    --worker WORKER --workers WORKERS --dtype DTYPE EXTRA && break
  echo "worker failed on attempt $attempt"; sleep 60
DONE
"""


BUILDER = r"""#!/bin/bash
set -Eeuo pipefail
exec > >(tee /var/log/i5-build.log) 2>&1
export AWS_DEFAULT_REGION=us-east-1 HOME=/root
ROOT=s3://BUCKET/PREFIX
finish() { aws s3 cp /var/log/i5-build.log $ROOT/logs/build-WAVE.log --only-show-errors || true; shutdown -h now; }
trap finish EXIT
shutdown -h +MINUTES
( while sleep 60; do aws s3 cp /var/log/i5-build.log $ROOT/logs/build-WAVE.log --only-show-errors || true; done ) &
dnf -y -q install python3.11 python3.11-pip
python3.11 -m pip install -q --disable-pip-version-check 'boto3==1.40.0' 'pyarrow==22.0.0' 'huggingface_hub>=0.34'
mkdir -p /opt/rt/spark_cpt /work && cd /opt/rt
aws s3 cp $ROOT/runtime/i5_shards.py spark_cpt/ --only-show-errors
export HF_TOKEN=$(aws ssm get-parameter --name /terminus/retokenization-v2/hf-token --with-decryption --query Parameter.Value --output text)
export HF_HUB_ENABLE_HF_TRANSFER=0
python3.11 -u -m spark_cpt.i5_shards --output $ROOT/ --wave WAVE --sources SOURCES --download /work/hf FINAL
"""


def build(args, prefix, ec2):
    script = BUILDER
    for key, value in {"BUCKET": BUCKET, "PREFIX": prefix, "WAVE": args.build_wave, "MINUTES": str(int(args.hours * 60)),
                       "SOURCES": args.build_sources, "FINAL": "--final" if args.final else ""}.items():
        script = script.replace(key, value)
    for subnet in SUBNETS:
        try:
            out = ec2.run_instances(
                ImageId="ami-0c230065b91270bc6", InstanceType="c7i.16xlarge", MinCount=1, MaxCount=1,
                IamInstanceProfile={"Name": ROLE + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG], "AssociatePublicIpAddress": True}],
                BlockDeviceMappings=[{"DeviceName": "/dev/xvda", "Ebs": {"VolumeSize": 300, "VolumeType": "gp3",
                                      "Throughput": 500, "Iops": 6000, "DeleteOnTermination": True}}],
                MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                UserData=base64.b64encode(script.encode()).decode(),
                TagSpecifications=[{"ResourceType": "instance", "Tags": [
                    {"Key": "Name", "Value": f"spark-{args.run}-build-{args.build_wave}"}, {"Key": "project", "Value": "spark-cpt"}]}])
            print(f"builder {args.build_wave}: {out['Instances'][0]['InstanceId']} c7i.16xlarge {subnet}")
            return
        except Exception as exc:
            print(f"{subnet}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default="bodhan-i5-20261122", help="S3 prefix under spark-cpt/")
    parser.add_argument("--input", help="shards path relative to the run prefix")
    parser.add_argument("--output", help="output path relative to the run prefix")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--build-wave", help="instead of translating, launch one CPU VM that builds this shard wave")
    parser.add_argument("--build-sources", default="ifchat,knowledge,general,tooluse,dapo,deepscaler")
    parser.add_argument("--final", action="store_true", help="the built wave is the last one")
    parser.add_argument("--only", help="space-separated worker indices to (re)launch")
    parser.add_argument("--hours", type=float, required=True,
                        help="power-off deadline in hours; 0 keeps the VM until its shards are done")
    parser.add_argument("--dtype", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument("--limit-shards", type=int)
    parser.add_argument("--type", default="g6e.xlarge")
    args = parser.parse_args()
    prefix = f"spark-cpt/{args.run}"
    s3, iam, ec2 = boto3.client("s3"), boto3.client("iam"), boto3.client("ec2", region_name="us-east-1")
    for name in ("i5_translate.py", "translate_bakeoff.py", "i5_shards.py"):
        s3.upload_file(str(HERE / name), BUCKET, f"{prefix}/runtime/{name}")
    iam.put_role_policy(RoleName=ROLE + "-worker", PolicyName=f"spark-{args.run}-write", PolicyDocument=json.dumps({
        "Version": "2012-10-17", "Statement": [{"Effect": "Allow",
        "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:AbortMultipartUpload"],
        "Resource": f"arn:aws:s3:::{BUCKET}/{prefix}/*"}]}))
    if args.build_wave:
        return build(args, prefix, ec2)
    outname = args.output.strip("/").replace("/", "-")
    launched = []
    for worker in (map(int, args.only.split()) if args.only else range(args.workers)):
        until_done = args.hours <= 0
        script = USER_DATA
        fields = [
            ("BUCKET", BUCKET), ("PREFIX", prefix), ("OUTNAME", outname), ("WORKERS", str(args.workers)),
            ("WORKER", str(worker)), ("INPUT", args.input.strip("/")), ("OUTPUT", args.output.strip("/")),
            ("DTYPE", args.dtype), ("EXTRA", f"--limit-shards {args.limit_shards}" if args.limit_shards else ""),
            ("ENDING", "" if until_done else "shutdown -h now;"),
            ("DEADLINE", ":" if until_done else f"shutdown -h +{int(args.hours * 60)}"),
            ("LOOP", "attempt=0; while true; do attempt=$((attempt+1));" if until_done else "for attempt in 1 2 3 4 5; do"),
            ("DONE", "done\nshutdown -h now" if until_done else "done"),
        ]
        for key, value in fields:
            script = script.replace(key, value)
        error = None
        for i in range(len(SUBNETS)):
            subnet = SUBNETS[(worker + i) % len(SUBNETS)]
            try:
                out = ec2.run_instances(
                    ImageId=AMI, InstanceType=args.type, MinCount=1, MaxCount=1, KeyName="alt-direction-probe",
                    IamInstanceProfile={"Name": ROLE + "-profile"}, InstanceInitiatedShutdownBehavior="terminate",
                    NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG], "AssociatePublicIpAddress": True}],
                    BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 150, "VolumeType": "gp3",
                                                                             "DeleteOnTermination": True}}],
                    MetadataOptions={"HttpTokens": "required", "HttpEndpoint": "enabled"},
                    UserData=base64.b64encode(script.encode()).decode(),
                    TagSpecifications=[{"ResourceType": "instance", "Tags": [
                        {"Key": "Name", "Value": f"spark-{args.run}-{outname}-w{worker}"},
                        {"Key": "project", "Value": "spark-cpt"}]}])
                launched.append((worker, out["Instances"][0]["InstanceId"], subnet)); break
            except Exception as exc:
                error = exc
        else:
            print(f"worker {worker}: no capacity in any subnet: {error}")
    for worker, instance, subnet in launched:
        print(f"worker {worker}: {instance} {args.type} {subnet}")


if __name__ == "__main__":
    main()
