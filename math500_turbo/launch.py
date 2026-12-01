from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shlex
import tarfile
import time

import boto3
import botocore.exceptions

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "codex-deploy"
REGION = "us-east-1"
BUCKET = "sias-indic-pipeline"
PREFIX = "scratch/math500-turbo-20261130-u3120"
CHECKPOINT_KEY = "scratch/sfteval-20261130-u3120/sft.pt"
REFERENCE_PREFIX = "scratch/chatvec-20261126/post-65k-v5"
AMI = "ami-020971c2de8d4cbca"
KEY = "alt-direction-probe"
SG = "sg-05ef13d06a16a4c2b"
SUBNETS = [
    "subnet-0e349e2dc3231614a",
    "subnet-0ba5bb2cbcc58e3f6",
    "subnet-0c53608a624bc6376",
    "subnet-02a02211657760503",
    "subnet-02f0d96f050eec254",
    "subnet-0b9a4f7fc82842463",
]
ROLES = (("a10g", "g5.2xlarge"), ("l4", "g6.2xlarge"))
PLUGIN_COMMIT = "62f1193685854c1731d9f333342c4a965aeb9684"
HF_FILES = (
    "config.json",
    "configuration_spark.py",
    "modeling_spark.py",
    "generation_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)

RUNNER = r"""#!/bin/bash
set -euo pipefail
export HOME=/root
mkdir -p /root/w/results /root/w/reference
exec >> /var/log/math500-turbo.log 2>&1
sysctl -w vm.overcommit_memory=1
shutdown -h +720
log() { curl -sS -f --retry 5 --retry-all-errors -T /var/log/math500-turbo.log __LOG_URL__ -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/math500-results.tar.gz results 2>/dev/null || true; curl -sS -f --retry 5 --retry-all-errors -T /tmp/math500-results.tar.gz __RESULTS_URL__ -o /dev/null || true; }
(while sleep 60; do log; done) &
LOG_PID=$!
cleanup() { trap - EXIT; kill "$LOG_PID" 2>/dev/null || true; results; log; shutdown -h now; }
trap cleanup EXIT

date -u
nvidia-smi
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y aria2 ninja-build
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:/opt/vllm/bin:$PATH"
uv python install 3.12
uv venv /opt/vllm --python 3.12

get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
cd /root/w
get __CODE_URL__ code.tar.gz
tar xzf code.tar.gz
__REFERENCE_DOWNLOADS__
aria2c --allow-overwrite=true --auto-file-renaming=false --max-connection-per-server=16 --split=16 \
  --min-split-size=16M --summary-interval=30 --console-log-level=warn --out=sft.pt __CHECKPOINT_URL__ &
CHECKPOINT_PID=$!

uv pip install --python /opt/vllm/bin/python "vllm==0.32.0"
git clone --filter=blob:none https://github.com/XHToken/Spark-plugin.git /opt/Spark-plugin
git -C /opt/Spark-plugin checkout __PLUGIN_COMMIT__
uv pip install --python /opt/vllm/bin/python -e /opt/Spark-plugin --no-deps
uv pip install --python /opt/vllm/bin/python datasets safetensors "math-verify[antlr4_13_2]"
wait "$CHECKPOINT_PID"

export PYTHONPATH=/root/w
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export BENCHMARK_PUT_URL=__BENCHMARK_PUT_URL__
export DECISION_GET_URL=__DECISION_GET_URL__
export FINAL_PUT_URL=__FINAL_PUT_URL__
export CHECKPOINT_S3=__CHECKPOINT_S3__
export CHECKPOINT_ETAG=__CHECKPOINT_ETAG__
ok=0
for attempt in 1 2 3 4 5; do
  get __CODE_URL__ code.tar.gz
  tar xzf code.tar.gz
  if /opt/vllm/bin/python -u /root/w/remote_eval.py \
    --role __ROLE__ --checkpoint /root/w/sft.pt --reference /root/w/reference --work /root/w; then
    ok=1
    break
  fi
  echo "remote evaluation attempt $attempt failed; retrying with refreshed code"
  log
  sleep 60
done
[ "$ok" = 1 ]
"""


def session():
    return boto3.Session(profile_name=PROFILE, region_name=REGION)


def code_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(Path(__file__).resolve().with_name("remote_eval.py"), arcname="remote_eval.py")
        tar.add(Path(__file__).resolve().with_name("engine_config.json"), arcname="engine_config.json")
        tar.add(ROOT / "spark_cpt/chat_eval.py", arcname="spark_cpt/chat_eval.py")
        init = io.BytesIO(b"")
        info = tarfile.TarInfo("spark_cpt/__init__.py")
        info.size = 0
        tar.addfile(info, init)
    return buffer.getvalue()


def url(s3, operation: str, key: str) -> str:
    return s3.generate_presigned_url(
        operation,
        Params={"Bucket": BUCKET, "Key": key},
        ExpiresIn=7 * 24 * 3600,
    )


def launch_role(s3, ec2, prefix: str, role: str, instance_type: str, checkpoint: dict) -> str:
    role_prefix = f"{prefix}/{role}"
    replacements = {
        "__LOG_URL__": shlex.quote(url(s3, "put_object", f"{role_prefix}/runner.log")),
        "__RESULTS_URL__": shlex.quote(url(s3, "put_object", f"{role_prefix}/results.tar.gz")),
        "__CODE_URL__": shlex.quote(url(s3, "get_object", f"{prefix}/code.tar.gz")),
        "__CHECKPOINT_URL__": shlex.quote(url(s3, "get_object", CHECKPOINT_KEY)),
        "__BENCHMARK_PUT_URL__": shlex.quote(url(s3, "put_object", f"{role_prefix}/benchmark.json")),
        "__DECISION_GET_URL__": shlex.quote(url(s3, "get_object", f"{role_prefix}/decision.txt")),
        "__FINAL_PUT_URL__": shlex.quote(url(s3, "put_object", f"{role_prefix}/final.json")),
        "__CHECKPOINT_S3__": shlex.quote(f"s3://{BUCKET}/{CHECKPOINT_KEY}"),
        "__CHECKPOINT_ETAG__": shlex.quote(checkpoint["ETag"].strip('"')),
        "__PLUGIN_COMMIT__": PLUGIN_COMMIT,
        "__ROLE__": shlex.quote(role),
    }
    downloads = []
    for name in HF_FILES:
        source_key = f"{prefix}/reference/{name}"
        downloads.append(f"get {shlex.quote(url(s3, 'get_object', source_key))} reference/{name}")
    replacements["__REFERENCE_DOWNLOADS__"] = "\n".join(downloads)
    runner = RUNNER
    for marker, value in replacements.items():
        runner = runner.replace(marker, value)
    unresolved = [part for part in runner.split() if part.startswith("__") and part.endswith("__")]
    if unresolved:
        raise RuntimeError(f"unresolved runner markers: {unresolved}")
    runner_key = f"{role_prefix}/runner.sh"
    s3.put_object(Bucket=BUCKET, Key=runner_key, Body=runner.encode())
    user_data = (
        "#!/bin/bash\n"
        "shutdown -h +720\n"
        f"curl -sS -f --retry 10 -o /root/runner.sh {shlex.quote(url(s3, 'get_object', runner_key))} "
        "&& bash /root/runner.sh || shutdown -h now\n"
    )
    tags = [
        {"Key": "Name", "Value": f"ci1-math500-turbo-{role}"},
        {"Key": "purpose", "Value": "math500-thinking-u3120-single-gpu"},
        {"Key": "ci1-math500-prefix", "Value": prefix},
        {"Key": "ci1-math500-role", "Value": role},
        {"Key": "checkpoint", "Value": "sft_v1_s16384_ce/ckpt-0003120"},
    ]
    for subnet in SUBNETS:
        try:
            response = ec2.run_instances(
                ImageId=AMI,
                InstanceType=instance_type,
                KeyName=KEY,
                MinCount=1,
                MaxCount=1,
                NetworkInterfaces=[{
                    "DeviceIndex": 0,
                    "SubnetId": subnet,
                    "Groups": [SG],
                    "AssociatePublicIpAddress": True,
                }],
                BlockDeviceMappings=[{
                    "DeviceName": "/dev/sda1",
                    "Ebs": {
                        "VolumeSize": 120,
                        "VolumeType": "gp3",
                        "Iops": 6000,
                        "Throughput": 1000,
                        "DeleteOnTermination": True,
                    },
                }],
                InstanceInitiatedShutdownBehavior="terminate",
                MetadataOptions={"HttpEndpoint": "enabled", "HttpTokens": "required"},
                UserData=user_data,
                TagSpecifications=[
                    {"ResourceType": "instance", "Tags": tags},
                    {"ResourceType": "volume", "Tags": tags},
                ],
            )
            instance = response["Instances"][0]
            instance_id = instance["InstanceId"]
            print(json.dumps({
                "launched": instance_id,
                "role": role,
                "instance_type": instance_type,
                "subnet": subnet,
                "availability_zone": instance["Placement"]["AvailabilityZone"],
                "prefix": role_prefix,
            }), flush=True)
            return instance_id
        except botocore.exceptions.ClientError as error:
            print(json.dumps({
                "role": role,
                "instance_type": instance_type,
                "subnet": subnet,
                "error": error.response["Error"]["Code"],
            }), flush=True)
    raise RuntimeError(f"no capacity for {role}")


def launch(args) -> None:
    aws = session()
    s3, ec2 = aws.client("s3"), aws.client("ec2")
    existing = ec2.describe_instances(
        Filters=[
            {"Name": "tag:ci1-math500-prefix", "Values": [args.prefix]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]},
        ]
    )
    ids = [i["InstanceId"] for r in existing["Reservations"] for i in r["Instances"]]
    if ids:
        raise RuntimeError(f"instances already launched for this prefix: {ids}")
    checkpoint = s3.head_object(Bucket=BUCKET, Key=CHECKPOINT_KEY)
    if checkpoint["ContentLength"] != 18881573947:
        raise RuntimeError(f"unexpected checkpoint size: {checkpoint['ContentLength']}")
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    for name in HF_FILES:
        s3.copy_object(
            Bucket=BUCKET,
            Key=f"{args.prefix}/reference/{name}",
            CopySource={"Bucket": BUCKET, "Key": f"{REFERENCE_PREFIX}/{name}"},
        )
    launched = []
    try:
        for role, instance_type in ROLES:
            launched.append(launch_role(s3, ec2, args.prefix, role, instance_type, checkpoint))
    except Exception:
        if launched:
            ec2.terminate_instances(InstanceIds=launched)
        raise
    print(json.dumps({"launch_complete": launched, "prefix": args.prefix}), flush=True)


def instances(ec2, prefix: str):
    response = ec2.describe_instances(
        Filters=[{"Name": "tag:ci1-math500-prefix", "Values": [prefix]}]
    )
    found = [i for r in response["Reservations"] for i in r["Instances"]]
    return sorted(found, key=lambda item: item["LaunchTime"])


def status(args) -> None:
    aws = session()
    s3, ec2 = aws.client("s3"), aws.client("ec2")
    rows = []
    for instance in instances(ec2, args.prefix):
        tags = {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}
        rows.append({
            "id": instance["InstanceId"],
            "role": tags.get("ci1-math500-role"),
            "type": instance["InstanceType"],
            "state": instance["State"]["Name"],
            "az": instance["Placement"]["AvailabilityZone"],
            "launch_time": instance["LaunchTime"].isoformat(),
        })
    objects = s3.list_objects_v2(Bucket=BUCKET, Prefix=args.prefix)
    artifacts = [
        {"key": item["Key"], "size": item["Size"], "modified": item["LastModified"].isoformat()}
        for item in objects.get("Contents", [])
        if item["Key"].endswith(("benchmark.json", "final.json", "decision.txt", "results.tar.gz"))
    ]
    print(json.dumps({"instances": rows, "artifacts": artifacts}, indent=2))


def decide(args) -> None:
    aws = session()
    s3 = aws.client("s3")
    benchmarks = {}
    for role, _ in ROLES:
        key = f"{args.prefix}/{role}/benchmark.json"
        try:
            body = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
        except s3.exceptions.NoSuchKey:
            raise RuntimeError(f"missing benchmark: s3://{BUCKET}/{key}")
        benchmarks[role] = json.loads(body)
    winner = max(benchmarks, key=lambda role: benchmarks[role]["generated_tokens_per_second"])
    for role in ROLES:
        decision = "eval" if role[0] == winner else "stop"
        s3.put_object(
            Bucket=BUCKET,
            Key=f"{args.prefix}/{role[0]}/decision.txt",
            Body=decision.encode(),
        )
    print(json.dumps({
        "winner": winner,
        "speeds": {role: row["generated_tokens_per_second"] for role, row in benchmarks.items()},
        "benchmark_seconds": {role: row["benchmark_seconds"] for role, row in benchmarks.items()},
    }, indent=2))


def terminate(args) -> None:
    ec2 = session().client("ec2")
    ids = [
        instance["InstanceId"]
        for instance in instances(ec2, args.prefix)
        if instance["State"]["Name"] in {"pending", "running"}
    ]
    if ids:
        ec2.terminate_instances(InstanceIds=ids)
    print(json.dumps({"terminated": ids, "prefix": args.prefix}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default=PREFIX)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name, function in (("launch", launch), ("status", status), ("decide", decide), ("terminate", terminate)):
        subparser = subparsers.add_parser(name)
        subparser.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
