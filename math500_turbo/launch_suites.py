from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shlex
import sys
import tarfile

import botocore.exceptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math500_turbo.launch import (
    AMI,
    BUCKET,
    CHECKPOINT_KEY,
    HF_FILES,
    KEY,
    PLUGIN_COMMIT,
    REFERENCE_PREFIX,
    ROOT,
    SG,
    SUBNETS,
    session,
    url,
)

PREFIX = "scratch/spark-high-u3120-20261130"
SUITES = ("mmlu", "gsm", "reasoning")

RUNNER = r"""#!/bin/bash
set -euo pipefail
export HOME=/root
mkdir -p /root/w/results /root/w/reference
exec >> /var/log/spark-high.log 2>&1
sysctl -w vm.overcommit_memory=1
shutdown -h +1440
log() { curl -sS -f --retry 5 --retry-all-errors -T /var/log/spark-high.log __LOG_URL__ -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/spark-high-results.tar.gz results 2>/dev/null || true; curl -sS -f --retry 5 --retry-all-errors -T /tmp/spark-high-results.tar.gz __RESULTS_URL__ -o /dev/null || true; }
(while sleep 60; do log; done) &
LOG_PID=$!
(while sleep 300; do results; done) &
RESULTS_PID=$!
cleanup() { trap - EXIT; kill "$LOG_PID" "$RESULTS_PID" 2>/dev/null || true; results; log; shutdown -h now; }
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
uv pip install --python /opt/vllm/bin/python datasets safetensors immutabledict langdetect nltk absl-py emoji syllapy
uv pip install --python /opt/vllm/bin/python --no-deps lm_eval==0.4.13
if [ "__SUITE__" = "reasoning" ] && [ ! -d /root/w/IFBench ]; then
  git clone --depth 1 https://github.com/allenai/IFBench.git /root/w/IFBench
fi
wait "$CHECKPOINT_PID"

export HF_TOKEN=$(curl -sS -f __HF_TOKEN_URL__ || true)
export PYTHONPATH=/root/w/IFBench:/root/w
export HF_HUB_DISABLE_PROGRESS_BARS=1
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=true
export OMP_NUM_THREADS=1
export VLLM_USE_FLASHINFER_SAMPLER=0
export DONE_PUT_URL=__DONE_PUT_URL__
export CHECKPOINT_S3=__CHECKPOINT_S3__
export CHECKPOINT_ETAG=__CHECKPOINT_ETAG__
ok=0
for attempt in 1 2 3 4 5; do
  get __CODE_URL__ code.tar.gz
  tar xzf code.tar.gz
  if /opt/vllm/bin/python -u /root/w/remote_benchmarks.py \
    --suite __SUITE__ --checkpoint /root/w/sft.pt --reference /root/w/reference --work /root/w; then
    ok=1
    break
  fi
  echo "suite attempt $attempt failed; retrying from item checkpoints with refreshed code"
  results
  log
  sleep 60
done
[ "$ok" = 1 ]
results
"""


def code_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        here = Path(__file__).resolve().parent
        for name in ("remote_benchmarks.py", "remote_eval.py", "engine_config.json"):
            tar.add(here / name, arcname=name)
        for name in ("chat_eval.py", "indic_letter_eval.py", "i5_recheck.py"):
            tar.add(ROOT / "spark_cpt" / name, arcname=f"spark_cpt/{name}")
        tar.add(ROOT / "Alternate direction/scripts/eval_indic_mcq.py", arcname="indic_scripts/eval_indic_mcq.py")
        init = io.BytesIO(b"")
        info = tarfile.TarInfo("spark_cpt/__init__.py")
        info.size = 0
        tar.addfile(info, init)
    return buffer.getvalue()


def launch_suite(s3, ec2, prefix: str, suite: str, checkpoint: dict) -> str | None:
    suite_prefix = f"{prefix}/{suite}"
    replacements = {
        "__LOG_URL__": shlex.quote(url(s3, "put_object", f"{suite_prefix}/runner.log")),
        "__RESULTS_URL__": shlex.quote(url(s3, "put_object", f"{suite_prefix}/results.tar.gz")),
        "__CODE_URL__": shlex.quote(url(s3, "get_object", f"{prefix}/code.tar.gz")),
        "__CHECKPOINT_URL__": shlex.quote(url(s3, "get_object", CHECKPOINT_KEY)),
        "__HF_TOKEN_URL__": shlex.quote(url(s3, "get_object", "scratch/eval-hf-token")),
        "__DONE_PUT_URL__": shlex.quote(url(s3, "put_object", f"{suite_prefix}/done.json")),
        "__CHECKPOINT_S3__": shlex.quote(f"s3://{BUCKET}/{CHECKPOINT_KEY}"),
        "__CHECKPOINT_ETAG__": shlex.quote(checkpoint["ETag"].strip('"')),
        "__PLUGIN_COMMIT__": PLUGIN_COMMIT,
        "__SUITE__": shlex.quote(suite),
    }
    replacements["__REFERENCE_DOWNLOADS__"] = "\n".join(
        f"get {shlex.quote(url(s3, 'get_object', f'{prefix}/reference/{name}'))} reference/{name}"
        for name in HF_FILES
    )
    runner = RUNNER
    for marker, value in replacements.items():
        runner = runner.replace(marker, value)
    runner_key = f"{suite_prefix}/runner.sh"
    s3.put_object(Bucket=BUCKET, Key=runner_key, Body=runner.encode())
    user_data = (
        "#!/bin/bash\n"
        "shutdown -h +1440\n"
        f"curl -sS -f --retry 10 -o /root/runner.sh {shlex.quote(url(s3, 'get_object', runner_key))} "
        "&& bash /root/runner.sh || shutdown -h now\n"
    )
    tags = [
        {"Key": "Name", "Value": f"ci1-spark-high-{suite}"},
        {"Key": "purpose", "Value": "u3120-high-thinking-evaluation"},
        {"Key": "ci1-spark-high-prefix", "Value": prefix},
        {"Key": "ci1-spark-high-suite", "Value": suite},
        {"Key": "checkpoint", "Value": "sft_v1_s16384_ce/ckpt-0003120"},
    ]
    for instance_type in ("g5.2xlarge", "g5.xlarge"):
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
                print(json.dumps({
                    "launched": instance["InstanceId"],
                    "suite": suite,
                    "instance_type": instance_type,
                    "availability_zone": instance["Placement"]["AvailabilityZone"],
                }), flush=True)
                return instance["InstanceId"]
            except botocore.exceptions.ClientError as error:
                print(json.dumps({
                    "suite": suite,
                    "instance_type": instance_type,
                    "subnet": subnet,
                    "error": error.response["Error"]["Code"],
                }), flush=True)
    return None


def launch(args) -> None:
    aws = session()
    s3, ec2 = aws.client("s3"), aws.client("ec2")
    existing = ec2.describe_instances(Filters=[
        {"Name": "tag:ci1-spark-high-prefix", "Values": [args.prefix]},
        {"Name": "instance-state-name", "Values": ["pending", "running"]},
    ])
    if any(r["Instances"] for r in existing["Reservations"]):
        raise RuntimeError("active instances already use this prefix")
    checkpoint = s3.head_object(Bucket=BUCKET, Key=CHECKPOINT_KEY)
    if checkpoint["ContentLength"] != 18881573947:
        raise RuntimeError("checkpoint size changed")
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    for name in HF_FILES:
        s3.copy_object(
            Bucket=BUCKET,
            Key=f"{args.prefix}/reference/{name}",
            CopySource={"Bucket": BUCKET, "Key": f"{REFERENCE_PREFIX}/{name}"},
        )
    launched = {}
    for suite in args.suites.split(","):
        instance_id = launch_suite(s3, ec2, args.prefix, suite, checkpoint)
        launched[suite] = instance_id
    print(json.dumps({"launch_complete": launched, "prefix": args.prefix}), flush=True)


def instances(ec2, prefix: str):
    response = ec2.describe_instances(Filters=[
        {"Name": "tag:ci1-spark-high-prefix", "Values": [prefix]},
    ])
    found = [instance for reservation in response["Reservations"] for instance in reservation["Instances"]]
    return sorted(found, key=lambda instance: instance["LaunchTime"])


def status(args) -> None:
    aws = session()
    s3, ec2 = aws.client("s3"), aws.client("ec2")
    rows = []
    for instance in instances(ec2, args.prefix):
        tags = {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}
        rows.append({
            "id": instance["InstanceId"],
            "suite": tags.get("ci1-spark-high-suite"),
            "type": instance["InstanceType"],
            "state": instance["State"]["Name"],
            "az": instance["Placement"]["AvailabilityZone"],
        })
    objects = s3.list_objects_v2(Bucket=BUCKET, Prefix=args.prefix)
    artifacts = [
        {"key": item["Key"], "size": item["Size"], "modified": item["LastModified"].isoformat()}
        for item in objects.get("Contents", [])
        if item["Key"].endswith(("done.json", "results.tar.gz"))
    ]
    print(json.dumps({"instances": rows, "artifacts": artifacts}, indent=2))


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
    launch_parser = subparsers.add_parser("launch")
    launch_parser.add_argument("--suites", default=",".join(SUITES))
    launch_parser.set_defaults(function=launch)
    for name, function in (("status", status), ("terminate", terminate)):
        subparser = subparsers.add_parser(name)
        subparser.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
