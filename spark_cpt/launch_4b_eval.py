"""Launch one A10G that transplants Spark-X2.6-4B onto the 65K tokenizer and scores it.

Downloads the Hub 4B on the VM, resizes embeddings with ``transplant.py`` (kept rows copied,
Indic rows = mean of constituents), then runs ``chat_eval.py`` with Spark's published sampler
(thinking high, temperature 1.0, top_p 0.95). AIME is not in the task list. The instance
terminates itself. Does not touch the training pods.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import tarfile
import time

import boto3
import botocore.exceptions

ROOT = Path(__file__).resolve().parents[1]
BUCKET = "sias-indic-pipeline"
AMI = "ami-020971c2de8d4cbca"
KEY = "alt-direction-probe"
SG = "sg-05ef13d06a16a4c2b"
SUBNETS = ["subnet-0e349e2dc3231614a", "subnet-0ba5bb2cbcc58e3f6", "subnet-0c53608a624bc6376",
           "subnet-02a02211657760503", "subnet-02f0d96f050eec254", "subnet-0b9a4f7fc82842463"]
TYPES = ["g5.2xlarge", "g5.4xlarge"]

RUNNER = r"""#!/bin/bash
set -u
export HOME=/root
exec >> /var/log/sfteval.log 2>&1
shutdown -h +__HOURS_MIN__
log() { curl -sS -f --retry 5 --retry-all-errors -T /var/log/sfteval.log "__LOG__" -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/results.tar.gz results 2>/dev/null; curl -sS -f --retry 5 --retry-all-errors -T /tmp/results.tar.gz "__RESULTS__" -o /dev/null || true; }
trap 'results; log; shutdown -h now' EXIT
date -u; nvidia-smi
python3 -m venv /root/venv && . /root/venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q transformers==4.57.1 tokenizers==0.22.2 huggingface_hub==0.36.2 datasets==4.8.5 fsspec==2026.2.0 pyarrow==25.0.1 numpy==2.2.6 safetensors==0.8.0 sentencepiece==0.2.3 protobuf==7.36.2 accelerate==1.15.0 langdetect immutabledict nltk || exit 1
pip install -q --no-deps lm_eval==0.4.13 || exit 1
mkdir -p /root/w/results /root/w/tokv5 && cd /root/w
get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
get "__CODE__" code.tar.gz && tar xzf code.tar.gz
get "__TOKJSON__" tokv5/tokenizer.json
get "__IDMAP__" tokv5/id_map.json
export HF_TOKEN=$(curl -sS -f "__TOKEN__") PYTHONPATH=/root/w HF_HUB_DISABLE_TELEMETRY=1
python -u - << 'PY' || exit 1
from huggingface_hub import snapshot_download
p = snapshot_download("XHToken/Spark-X2.6-4B", cache_dir="/root/hf",
                      allow_patterns=["*.json", "*.safetensors", "*.py", "*.jinja", "*.txt"])
open("/root/w/snapshot.path", "w").write(p)
print("snapshot", p)
PY
log
python -u -m spark_cpt.transplant --model-dir "$(cat /root/w/snapshot.path)" --tokenizer-dir /root/w/tokv5 --output /root/w/x26-4b-65k
python -c "import json; print(json.load(open('/root/w/x26-4b-65k/transplant.json')))"
log
export EVAL_PUBLISHED=1 EVAL_NEW_TOKENS=131072 EVAL_THINKING=high EVAL_CONTEXT=131072 EVAL_KV_GIB=3 GSM_N=1319 GSM_FINISH=0
python -c "
from spark_cpt.chat_eval import Model
m = Model('x26-4b-65k', 1)
print(m.generate([m.prompt([{'role': 'user', 'content': 'What is 2+2?'}], thinking=True)], 64, finish=False))" || exit 1
IFS='|' read -r -a groups <<< "__GROUPS__"
run_group() {
  CUDA_VISIBLE_DEVICES=$1 python -u -m spark_cpt.chat_eval --model x26-4b-65k --name "__NAME__" --tasks "$2" --out "results/g$3" --batch 2
  echo "DONE g$3 $2"
  results; log
}
date -u; echo "== ${groups[0]}"
run_group 0 "${groups[0]}" 0
date -u; echo ALL_DONE
results; log
shutdown -h now
"""


def code_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ["spark_cpt/__init__.py", "spark_cpt/transplant.py", "spark_cpt/chat_eval.py",
                     "spark_cpt/i5_recheck.py"]:
            if (ROOT / name).exists():
                tar.add(ROOT / name, arcname=name)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="x26_4b_65k")
    parser.add_argument("--prefix", default="scratch/4beval-20261129")
    parser.add_argument("--groups", default="gsm8k_think,gpqa_diamond,ifeval,bfcl_simple")
    parser.add_argument("--hours", type=float, default=16)
    parser.add_argument("--types", default="g5.2xlarge,g5.4xlarge")
    args = parser.parse_args()
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key, bucket=BUCKET: s3.generate_presigned_url(op, Params={"Bucket": bucket, "Key": key},
                                                                   ExpiresIn=43200)
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    runner = (RUNNER.replace("__HOURS_MIN__", str(int(args.hours * 60)))
              .replace("__LOG__", url("put_object", f"{args.prefix}/out/sfteval.log"))
              .replace("__RESULTS__", url("put_object", f"{args.prefix}/out/results.tar.gz"))
              .replace("__CODE__", url("get_object", f"{args.prefix}/code.tar.gz"))
              .replace("__TOKJSON__", url("get_object", f"{args.prefix}/tokv5/tokenizer.json"))
              .replace("__IDMAP__", url("get_object", f"{args.prefix}/tokv5/id_map.json"))
              .replace("__TOKEN__", url("get_object", "scratch/eval-hf-token"))
              .replace("__GROUPS__", args.groups)
              .replace("__NAME__", args.name))
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/runner.sh", Body=runner.encode())
    user_data = ('#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                 f'"{url("get_object", f"{args.prefix}/runner.sh")}" && bash /root/runner.sh\n')
    for itype in args.types.split(","):
        for subnet in SUBNETS:
            try:
                out = ec2.run_instances(
                    ImageId=AMI, InstanceType=itype, KeyName=KEY, MinCount=1, MaxCount=1,
                    NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG],
                                        "AssociatePublicIpAddress": True}],
                    BlockDeviceMappings=[{"DeviceName": "/dev/sda1",
                                          "Ebs": {"VolumeSize": 200, "VolumeType": "gp3",
                                                  "DeleteOnTermination": True}}],
                    InstanceInitiatedShutdownBehavior="terminate", UserData=user_data,
                    TagSpecifications=[{"ResourceType": "instance", "Tags": [
                        {"Key": "Name", "Value": "spark-4b-65k-eval"},
                        {"Key": "purpose", "Value": args.name}]}])
                inst = out["Instances"][0]
                print(f"launched {inst['InstanceId']} {itype} {subnet} {args.prefix} "
                      f"{time.strftime('%H:%M:%SZ', time.gmtime())}")
                return
            except botocore.exceptions.ClientError as error:
                print(f"{itype} {subnet}: {error.response['Error']['Code']}")
    raise SystemExit("no capacity")


if __name__ == "__main__":
    main()
