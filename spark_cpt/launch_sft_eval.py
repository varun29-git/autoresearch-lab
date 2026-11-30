"""Launch one A10G VM that scores an SFT checkpoint with chat_eval.py.

The VM writes the trainer weights as a Spark safetensors directory (chat_vector.py at
lambda 0, which leaves the weights unchanged), runs chat_eval.py task by task, uploads
results after every task, and powers off (instance-initiated shutdown terminates it).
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
WEIGHTS_BUCKET = "nemotron-training-data-us-east-1"
REF = "scratch/chatvec-20261126"
AMI = "ami-020971c2de8d4cbca"
KEY = "alt-direction-probe"
SG = "sg-05ef13d06a16a4c2b"
SUBNETS = ["subnet-0e349e2dc3231614a", "subnet-0ba5bb2cbcc58e3f6", "subnet-0c53608a624bc6376",
           "subnet-02a02211657760503", "subnet-02f0d96f050eec254", "subnet-0b9a4f7fc82842463"]
TYPES = ["g5.2xlarge", "g5.4xlarge"]
DIRS = ["base-65k-v5", "post-65k-v5"]
DIR_FILES = ["chat_template.jinja", "config.json", "configuration_spark.py", "generation_config.json",
             "model.safetensors", "modeling_spark.py", "special_tokens_map.json",
             "tokenizer.json", "tokenizer_config.json", "transplant.json"]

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
python -c "import transformers, safetensors, datasets, accelerate, lm_eval; print(transformers.__version__, datasets.__version__)" || exit 1
log
mkdir -p /root/w/results /root/w/merge && cd /root/w
get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
get "__CODE__" code.tar.gz && tar xzf code.tar.gz
export HF_TOKEN=$(curl -sS -f "__TOKEN__") PYTHONPATH=/root/w
( ok=0; for i in $(seq 1 240); do curl -sS -f --retry 2 -o sft.pt "__WEIGHTS__" 2>/dev/null && ok=1 && break; rm -f sft.pt; echo "weights not ready $i"; sleep 20; done; [ "$ok" = 1 ] ) &
weights_pid=$!
__DOWNLOADS__
wait "$weights_pid" || exit 1
date -u; ls -la . base-65k-v5 post-65k-v5; log
python -u -m spark_cpt.chat_vector --cpt sft.pt --base base-65k-v5 --post post-65k-v5 --lambdas 0 --hf --out merge || exit 1
rm -f sft.pt merge/*.pt; df -h /; log
python -c "
from spark_cpt.chat_eval import Model
m = Model('merge/hf-l0', 1)
print(m.generate([m.prompt([{'role': 'user', 'content': 'What is 2+2?'}])], 64, finish=False))" || exit 1
IFS='|' read -r -a groups <<< "__GROUPS__"
ngpu=$(nvidia-smi -L | wc -l)
run_group() {
  __ENV__ CUDA_VISIBLE_DEVICES=$1 python -u -m spark_cpt.chat_eval --model merge/hf-l0 --name "__NAME__" --tasks "$2" --out "results/g$3"
  echo "DONE g$3 $2"
  results; log
}
if [ "$ngpu" -ge "${#groups[@]}" ]; then
  pids=()
  for i in "${!groups[@]}"; do
    date -u; echo "== gpu $i ${groups[$i]}"
    run_group "$i" "${groups[$i]}" "$i" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || echo "group failed"; done
else
  date -u; echo "== ${groups[0]}"
  run_group 0 "${groups[0]}" 0
fi
date -u; echo ALL_DONE
results; log
shutdown -h now
"""


def code_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ["spark_cpt/__init__.py", "spark_cpt/chat_vector.py", "spark_cpt/chat_eval.py",
                     "spark_cpt/i5_recheck.py"]:
            if (ROOT / name).exists():
                tar.add(ROOT / name, arcname=name)
        tar.add(ROOT / "terminus", arcname="terminus",
                filter=lambda t: None if "__pycache__" in t.name else t)
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="spark-cpt/scratch/sft-v1-s4096-u1192-bf16.pt",
                        help=f"bf16 export key in {WEIGHTS_BUCKET}")
    parser.add_argument("--name", default="sft_v1_s4096_u1192")
    parser.add_argument("--prefix", default="scratch/sfteval-20261128-u1192")
    parser.add_argument("--groups", default="bfcl_simple,gpqa_diamond|gsm8k,gsm8k_indic|gsm8k_think|ifeval",
                        help="pipe-separated task groups; one GPU each when the machine has enough GPUs")
    parser.add_argument("--hours", type=float, default=8)
    parser.add_argument("--env", default="", help="variable assignments prefixed to chat_eval")
    parser.add_argument("--types", default="", help="comma-separated instance types; skips the 4-GPU attempt")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key, bucket=BUCKET: s3.generate_presigned_url(op, Params={"Bucket": bucket, "Key": key},
                                                                   ExpiresIn=43200)
    s3.put_object(Bucket=BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    groups = [g for g in args.groups.split("|") if g]
    downloads = [f'get "{url("get_object", f"{REF}/{d}/{f}")}" {d}/{f}' for d in DIRS for f in DIR_FILES]

    def runner_for(prefix, group_text):
        return (RUNNER.replace("__HOURS_MIN__", str(int(args.hours * 60)))
                .replace("__LOG__", url("put_object", f"{prefix}/out/sfteval.log"))
                .replace("__RESULTS__", url("put_object", f"{prefix}/out/results.tar.gz"))
                .replace("__CODE__", url("get_object", f"{args.prefix}/code.tar.gz"))
                .replace("__TOKEN__", url("get_object", "scratch/eval-hf-token"))
                .replace("__WEIGHTS__", url("get_object", args.weights, WEIGHTS_BUCKET))
                .replace("__DOWNLOADS__", "\n".join(downloads))
                .replace("__GROUPS__", group_text)
                .replace("__NAME__", args.name)
                .replace("__ENV__", args.env))

    def launch(prefix, group_text, types):
        runner = runner_for(prefix, group_text)
        s3.put_object(Bucket=BUCKET, Key=f"{prefix}/runner.sh", Body=runner.encode())
        user_data = ('#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                     f'"{url("get_object", f"{prefix}/runner.sh")}" && bash /root/runner.sh\n')
        for itype in types:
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
                            {"Key": "Name", "Value": "spark-sft-eval"},
                            {"Key": "purpose", "Value": args.name}]}])
                    inst = out["Instances"][0]
                    print(f"launched {inst['InstanceId']} {itype} {subnet} {prefix} "
                          f"{time.strftime('%H:%M:%SZ', time.gmtime())}")
                    return inst["InstanceId"]
                except botocore.exceptions.ClientError as error:
                    print(f"{itype} {subnet}: {error.response['Error']['Code']}")
        return None

    if args.dry_run:
        print(runner_for(args.prefix, "|".join(groups)).split("for task", 1)[0][:400])
        return
    if args.types:
        if launch(args.prefix, "|".join(groups), args.types.split(",")) is None:
            raise SystemExit("no capacity")
        return
    if launch(args.prefix, "|".join(groups), ["g5.12xlarge", "g5.24xlarge"]):
        return
    print("no 4-GPU capacity, launching one GPU per group")
    launched = []
    for i, group in enumerate(groups):
        ident = launch(f"{args.prefix}/g{i}", group, TYPES)
        if ident is None:
            raise SystemExit(f"no capacity for group {i}: {group}; already up: {launched}")
        launched.append(ident)


if __name__ == "__main__":
    main()
