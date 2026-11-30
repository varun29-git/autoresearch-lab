"""Launch one L40S/A10G VM that merges the chat vector into a CPT checkpoint and scores the merges.

The VM waits for the checkpoint upload marker, builds the merges with chat_vector.py,
runs chat_eval.py on the post-trained reference and each merge, uploads results after
every model, and powers off (instance-initiated shutdown terminates it).
"""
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
TYPES = ["g6e.2xlarge", "g6e.4xlarge", "g5.4xlarge", "g5.8xlarge"]
DIRS = ["base-65k-v5", "post-65k-v5"]
DIR_FILES = ["chat_template.jinja", "config.json", "configuration_spark.py", "generation_config.json",
             "model.safetensors", "modeling_spark.py", "special_tokens_map.json",
             "tokenizer.json", "tokenizer_config.json", "transplant.json"]
MODELS = [("post", "post-65k-v5"), ("l1", "merge/hf-l1"), ("l0.5", "merge/hf-l0.5"),
          ("l1-newrows", "merge/hf-l1-newrows"), ("l0", "merge/hf-l0")]

RUNNER = r"""#!/bin/bash
set -u
export HOME=/root
exec >> /var/log/chatvec.log 2>&1
shutdown -h +__HOURS_MIN__
log() { curl -sS -f --retry 5 --retry-all-errors -T /var/log/chatvec.log "__LOG__" -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/results.tar.gz results merge/REPORT*.json 2>/dev/null; curl -sS -f --retry 5 --retry-all-errors -T /tmp/results.tar.gz "__RESULTS__" -o /dev/null || true; }
trap 'results; log; shutdown -h now' EXIT
date -u; nvidia-smi
python3 -m venv /root/venv && . /root/venv/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -q transformers==4.57.1 tokenizers==0.22.2 huggingface_hub==0.36.2 datasets==4.8.5 fsspec==2026.2.0 pyarrow==25.0.1 numpy==2.2.6 safetensors==0.8.0 sentencepiece==0.2.3 protobuf==7.36.2 accelerate==1.15.0 langdetect immutabledict nltk || exit 1
pip install -q --no-deps lm_eval==0.4.13 || exit 1
python -c "import transformers, safetensors, datasets, accelerate, lm_eval; print(transformers.__version__, datasets.__version__)" || exit 1
log
mkdir -p /root/w/results /root/w/merge && cd /root/w
get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
get "__CODE__" code.tar.gz && tar xzf code.tar.gz
export HF_TOKEN=$(curl -sS -f "__TOKEN__") PYTHONPATH=/root/w
until curl -sS -f -o /dev/null "__MARKER__"; do sleep 30; done
date -u; echo upload marker present
__DOWNLOADS__
date -u; ls -la . base-65k-v5 post-65k-v5; log
python -c "
from spark_cpt.chat_eval import Model
m = Model('post-65k-v5', 1)
print(m.generate([m.prompt([{'role': 'user', 'content': 'Say hello.'}])], 16))" || exit 1
python -u -m spark_cpt.chat_vector --cpt ckpt.pt --base base-65k-v5 --post post-65k-v5 --lambdas 0,0.5,1.0 --hf --out merge || exit 1
python -u -m spark_cpt.chat_vector --cpt ckpt.pt --base base-65k-v5 --post post-65k-v5 --lambdas 1.0 --cpt-new-rows --hf --out merge || exit 1
rm -f ckpt.pt merge/*.pt; df -h /; results; log
for pair in __MODELS__; do
  name=${pair%%=*}; path=${pair#*=}
  date -u; echo "== $name $path"
  python -u -m spark_cpt.chat_eval --model "$path" --name "$name" --out results
  results; log
done
date -u; echo ALL_DONE
results; log
shutdown -h now
"""


def code_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ["spark_cpt/__init__.py", "spark_cpt/chat_vector.py", "spark_cpt/chat_eval.py"]:
            if (ROOT / name).exists():
                tar.add(ROOT / name, arcname=name)
        tar.add(ROOT / "terminus", arcname="terminus",
                filter=lambda t: None if "__pycache__" in t.name else t)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="scratch/chatvec-20261126")
    parser.add_argument("--hours", type=float, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key: s3.generate_presigned_url(op, Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=43200)
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    downloads = [f'get "{url("get_object", f"{args.prefix}/ckpt.pt")}" ckpt.pt']
    downloads += [f'get "{url("get_object", f"{args.prefix}/{d}/{f}")}" {d}/{f}' for d in DIRS for f in DIR_FILES]
    runner = (RUNNER.replace("__HOURS_MIN__", str(int(args.hours * 60)))
              .replace("__LOG__", url("put_object", f"{args.prefix}/out/chatvec.log"))
              .replace("__RESULTS__", url("put_object", f"{args.prefix}/out/results.tar.gz"))
              .replace("__CODE__", url("get_object", f"{args.prefix}/code.tar.gz"))
              .replace("__TOKEN__", url("get_object", "scratch/eval-hf-token"))
              .replace("__MARKER__", url("get_object", f"{args.prefix}/UPLOADED.json"))
              .replace("__DOWNLOADS__", "\n".join(downloads))
              .replace("__MODELS__", " ".join(f"{n}={p}" for n, p in MODELS)))
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/runner.sh", Body=runner.encode())
    user_data = f'#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh "{url("get_object", f"{args.prefix}/runner.sh")}" && bash /root/runner.sh\n'
    if args.dry_run:
        print(runner[:400])
        return
    for itype in TYPES:
        for subnet in SUBNETS:
            try:
                out = ec2.run_instances(
                    ImageId=AMI, InstanceType=itype, KeyName=KEY, MinCount=1, MaxCount=1,
                    NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG],
                                        "AssociatePublicIpAddress": True}],
                    BlockDeviceMappings=[{"DeviceName": "/dev/sda1",
                                          "Ebs": {"VolumeSize": 200, "VolumeType": "gp3", "DeleteOnTermination": True}}],
                    InstanceInitiatedShutdownBehavior="terminate", UserData=user_data,
                    TagSpecifications=[{"ResourceType": "instance", "Tags": [
                        {"Key": "Name", "Value": "spark-chatvec-eval"}, {"Key": "purpose", "Value": "chat-vector-eval"}]}])
                inst = out["Instances"][0]
                print(f"launched {inst['InstanceId']} {itype} {subnet} {time.strftime('%H:%M:%SZ', time.gmtime())}")
                return
            except botocore.exceptions.ClientError as error:
                print(f"{itype} {subnet}: {error.response['Error']['Code']}")
    raise SystemExit("no capacity")


if __name__ == "__main__":
    main()
