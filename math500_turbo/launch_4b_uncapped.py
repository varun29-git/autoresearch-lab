from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shlex
import tarfile

import boto3
import botocore.exceptions

ROOT = Path(__file__).resolve().parents[1]
PROFILE = "codex-deploy"
REGION = "us-east-1"
BUCKET = "sias-indic-pipeline"
PREFIX = "scratch/4b-uncapped-vllm-20261201-v5"
EXTRA_PREFIX = "scratch/4b-uncapped-vllm-math500-gpqa-20261201"
GATE_KEY = "scratch/4b-gate-20261201/gate_en_stem.jsonl"
ANSWERS_KEY = "scratch/4b-uncapped-vllm-20261201/teacher_answers.json"
AMI = "ami-020971c2de8d4cbca"
KEY = "alt-direction-probe"
SG = "sg-05ef13d06a16a4c2b"
SUBNETS = [
    "subnet-0e349e2dc3231614a", "subnet-0ba5bb2cbcc58e3f6", "subnet-0c53608a624bc6376",
    "subnet-02a02211657760503", "subnet-02f0d96f050eec254", "subnet-0b9a4f7fc82842463",
]
PLUGIN_COMMIT = "62f1193685854c1731d9f333342c4a965aeb9684"

RUNNER = r"""#!/bin/bash
set -euo pipefail
export HOME=/root
mkdir -p /root/w/results /root/w/tokv5
exec >> /var/log/4b-uncapped.log 2>&1
shutdown -h +1440
log() { curl -sS -f --retry 5 --retry-all-errors -T /var/log/4b-uncapped.log __LOG_URL__ -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/4b-results.tar.gz results 2>/dev/null || true; curl -sS -f --retry 5 --retry-all-errors -T /tmp/4b-results.tar.gz __RESULTS_URL__ -o /dev/null || true; }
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
get __TOKENIZER_URL__ tokv5/tokenizer.json
get __IDMAP_URL__ tokv5/id_map.json

uv pip install --python /opt/vllm/bin/python "vllm==0.32.0"
git clone --filter=blob:none https://github.com/XHToken/Spark-plugin.git /opt/Spark-plugin
git -C /opt/Spark-plugin checkout __PLUGIN_COMMIT__
uv pip install --python /opt/vllm/bin/python -e /opt/Spark-plugin --no-deps
uv pip install --python /opt/vllm/bin/python \
  datasets==4.8.5 safetensors langdetect immutabledict nltk absl-py emoji syllapy \
  "math-verify[antlr4_13_2]"
uv pip install --python /opt/vllm/bin/python --no-deps lm_eval==0.4.13

export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=true OMP_NUM_THREADS=1
export VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=/root/w
/opt/vllm/bin/python - <<'PY'
from huggingface_hub import snapshot_download
p=snapshot_download("XHToken/Spark-X2.6-4B",cache_dir="/root/hf",
    allow_patterns=["*.json","*.safetensors","*.py","*.jinja","*.txt"])
open("/root/w/snapshot.path","w").write(p)
print("snapshot",p)
PY
/opt/vllm/bin/python -u -m spark_cpt.transplant --model-dir "$(cat /root/w/snapshot.path)" \
  --tokenizer-dir /root/w/tokv5 --output /root/w/model

export GATE_GET_URL=__GATE_GET_URL__
export ANSWERS_GET_URL=__ANSWERS_GET_URL__
export SUMMARY_PUT_URL=__SUMMARY_PUT_URL__
export FINAL_PUT_URL=__FINAL_PUT_URL__
__BATCH_EXPORTS__
ok=0
for attempt in 1 2 3; do
  if /opt/vllm/bin/python -u /root/w/__REMOTE_SCRIPT__; then ok=1; break; fi
  echo "uncapped evaluation attempt $attempt failed"
  log
  sleep 30
done
[ "$ok" = 1 ]
"""


def session():
    return boto3.Session(profile_name=PROFILE, region_name=REGION)


def code_tar():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        here = Path(__file__).resolve().parent
        for name in ("remote_eval.py", "remote_4b_uncapped.py", "remote_4b_extra.py"):
            tar.add(here / name, arcname=name)
        for name in ("transplant.py", "chat_eval.py", "i5_recheck.py", "i5_translate.py", "rl_rewards.py",
                     "identity_filter.py", "target_language.py", "translate_bakeoff.py"):
            tar.add(ROOT / "spark_cpt" / name, arcname=f"spark_cpt/{name}")
        for name in ("stem.py", "common.py"):
            tar.add(ROOT / "specialist_rl" / name, arcname=f"specialist_rl/{name}")
        for package in ("spark_cpt", "specialist_rl"):
            init = io.BytesIO(b"")
            info = tarfile.TarInfo(f"{package}/__init__.py")
            info.size = 0
            tar.addfile(info, init)
    return buffer.getvalue()


def url(s3, operation, key):
    return s3.generate_presigned_url(operation, Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=7 * 24 * 3600)


def instances(ec2, prefix):
    response = ec2.describe_instances(Filters=[{"Name": "tag:ci1-4b-uncapped-prefix", "Values": [prefix]}])
    return [i for r in response["Reservations"] for i in r["Instances"]]


def launch(args):
    aws = session()
    s3, ec2 = aws.client("s3"), aws.client("ec2")
    active = [i for i in instances(ec2, args.prefix) if i["State"]["Name"] in ("pending", "running")]
    if active:
        raise RuntimeError(f"active instance already uses prefix: {[i['InstanceId'] for i in active]}")
    s3.head_object(Bucket=BUCKET, Key=GATE_KEY)
    s3.head_object(Bucket=BUCKET, Key=ANSWERS_KEY)
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    exports = []
    for index in range(100):
        exports.append(f"export BATCH_PUT_URL_{index:05d}={shlex.quote(url(s3, 'put_object', f'{args.prefix}/out/batches/{index:05d}.jsonl'))}")
    replacements = {
        "__REMOTE_SCRIPT__": "remote_4b_extra.py" if args.suite == "extra" else "remote_4b_uncapped.py",
        "__LOG_URL__": shlex.quote(url(s3, "put_object", f"{args.prefix}/out/runner.log")),
        "__RESULTS_URL__": shlex.quote(url(s3, "put_object", f"{args.prefix}/out/results.tar.gz")),
        "__CODE_URL__": shlex.quote(url(s3, "get_object", f"{args.prefix}/code.tar.gz")),
        "__TOKENIZER_URL__": shlex.quote(url(s3, "get_object", "scratch/4beval-20261129/tokv5/tokenizer.json")),
        "__IDMAP_URL__": shlex.quote(url(s3, "get_object", "scratch/4beval-20261129/tokv5/id_map.json")),
        "__GATE_GET_URL__": shlex.quote(url(s3, "get_object", GATE_KEY)),
        "__ANSWERS_GET_URL__": shlex.quote(url(s3, "get_object", ANSWERS_KEY)),
        "__SUMMARY_PUT_URL__": shlex.quote(url(s3, "put_object", f"{args.prefix}/out/summary.json")),
        "__FINAL_PUT_URL__": shlex.quote(url(s3, "put_object", f"{args.prefix}/out/final.json")),
        "__PLUGIN_COMMIT__": PLUGIN_COMMIT,
        "__BATCH_EXPORTS__": "\n".join(exports),
    }
    runner = RUNNER
    for marker, value in replacements.items():
        runner = runner.replace(marker, value)
    unresolved = [part for part in runner.split() if part.startswith("__") and part.endswith("__")]
    if unresolved:
        raise RuntimeError(f"unresolved markers: {unresolved}")
    runner_key = f"{args.prefix}/runner.sh"
    s3.put_object(Bucket=BUCKET, Key=runner_key, Body=runner.encode())
    user_data = ("#!/bin/bash\nshutdown -h +1440\n"
                 f"curl -sS -f --retry 10 -o /root/runner.sh {shlex.quote(url(s3, 'get_object', runner_key))} "
                 "&& bash /root/runner.sh || shutdown -h now\n")
    tags = [
        {"Key": "Name", "Value": "spark-4b-uncapped-vllm"},
        {"Key": "purpose", "Value": "4b-stem-natural-eos-256k"},
        {"Key": "ci1-4b-uncapped-prefix", "Value": args.prefix},
    ]
    for subnet in SUBNETS:
        try:
            response = ec2.run_instances(
                ImageId=AMI, InstanceType="g5.2xlarge", KeyName=KEY, MinCount=1, MaxCount=1,
                NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG], "AssociatePublicIpAddress": True}],
                BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {
                    "VolumeSize": 200, "VolumeType": "gp3", "Iops": 6000, "Throughput": 1000,
                    "DeleteOnTermination": True}}],
                InstanceInitiatedShutdownBehavior="terminate",
                MetadataOptions={"HttpEndpoint": "enabled", "HttpTokens": "required"},
                UserData=user_data,
                TagSpecifications=[{"ResourceType": "instance", "Tags": tags},
                                   {"ResourceType": "volume", "Tags": tags}],
            )
            instance = response["Instances"][0]
            print(json.dumps({"launched": instance["InstanceId"], "type": "g5.2xlarge",
                              "az": instance["Placement"]["AvailabilityZone"], "prefix": args.prefix}), flush=True)
            return
        except botocore.exceptions.ClientError as error:
            print(json.dumps({"subnet": subnet, "error": error.response["Error"]["Code"]}), flush=True)
    raise RuntimeError("no A10G capacity")


def status(args):
    aws = session()
    s3, ec2 = aws.client("s3"), aws.client("ec2")
    rows = [{"id": i["InstanceId"], "type": i["InstanceType"], "state": i["State"]["Name"],
             "launch_time": i["LaunchTime"].isoformat()} for i in instances(ec2, args.prefix)]
    artifacts = []
    for item in s3.list_objects_v2(Bucket=BUCKET, Prefix=f"{args.prefix}/out").get("Contents", []):
        if item["Key"].endswith(("final.json", "summary.json", "runner.log", "results.tar.gz")):
            artifacts.append({"key": item["Key"], "size": item["Size"], "modified": item["LastModified"].isoformat()})
    print(json.dumps({"instances": rows, "artifacts": artifacts}, indent=2))


def terminate(args):
    ec2 = session().client("ec2")
    ids = [i["InstanceId"] for i in instances(ec2, args.prefix) if i["State"]["Name"] in ("pending", "running")]
    if ids:
        ec2.terminate_instances(InstanceIds=ids)
    print(json.dumps({"terminated": ids, "prefix": args.prefix}))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix")
    parser.add_argument("--suite", choices=("stem", "extra"), default="stem")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function in (("launch", launch), ("status", status), ("terminate", terminate)):
        sub.add_parser(name).set_defaults(function=function)
    args = parser.parse_args()
    args.prefix = args.prefix or (PREFIX if args.suite == "stem" else EXTRA_PREFIX)
    args.function(args)


if __name__ == "__main__":
    main()
