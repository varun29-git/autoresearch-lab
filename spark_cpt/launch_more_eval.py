"""Launch extra A10Gs for the benchmarks that are still queued.

``--only indic`` (default) is one GPU, letter-loglikelihood Indic suite, no GSM8K.
``--only indic-sft`` is a second GPU for IndicIFEval, identity, and FLORES translation.
``--only all`` also tries a 4-GPU AIME/IFBench box.
"""
import argparse
import io
from pathlib import Path
import tarfile
import time

import boto3
import botocore.exceptions

from spark_cpt.launch_sft_eval import AMI, BUCKET, DIRS, DIR_FILES, KEY, REF, SG, SUBNETS, WEIGHTS_BUCKET

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = "spark-cpt/scratch/sft-v1-s4096-u1192-bf16.pt"
NAME = "sft_v1_s4096_u1192"

SETUP = r"""#!/bin/bash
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
pip install -q transformers==4.57.1 tokenizers==0.22.2 huggingface_hub==0.36.2 datasets==4.8.5 fsspec==2026.2.0 pyarrow==25.0.1 numpy==2.2.6 safetensors==0.8.0 sentencepiece==0.2.3 protobuf==7.36.2 accelerate==1.15.0 langdetect immutabledict nltk absl-py emoji syllapy pydantic pydantic-settings httpx || exit 1
pip install -q --no-deps lm_eval==0.4.13 || exit 1
python -c "import nltk; nltk.download('punkt_tab', quiet=True); nltk.download('punkt', quiet=True)" || true
mkdir -p /root/w/results /root/w/merge && cd /root/w
get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
get "__CODE__" code.tar.gz && tar xzf code.tar.gz
export HF_TOKEN=$(curl -sS -f "__TOKEN__") PYTHONPATH=/root/w HF_HUB_DISABLE_PROGRESS_BARS=1
( ok=0; for i in $(seq 1 90); do curl -sS -f --retry 2 -o sft.pt "__WEIGHTS__" 2>/dev/null && ok=1 && break; rm -f sft.pt; echo "weights not ready $i"; sleep 20; done; [ "$ok" = 1 ] ) &
weights_pid=$!
__DOWNLOADS__
wait "$weights_pid" || exit 1
date -u; python -u -m spark_cpt.chat_vector --cpt sft.pt --base base-65k-v5 --post post-65k-v5 --lambdas 0 --hf --out merge || exit 1
rm -f sft.pt merge/*.pt
__WORK__
date -u; echo ALL_DONE
results; log
shutdown -h now
"""

GEN_WORK = r"""
git clone --depth 1 https://github.com/allenai/IFBench.git /root/w/IFBench || exit 1
export PYTHONPATH=/root/w/IFBench:/root/w IFBENCH_ROOT=/root/w/IFBench
run() {
  CUDA_VISIBLE_DEVICES=$1 python -u -m spark_cpt.chat_eval --model merge/hf-l0 --name __NAME__ \
    --tasks "$2" --batch 4 --shard "$3" --shards 2 --out "results/$4"
  echo "DONE $4"
  results; log
}
run 0 aime2026 0 aime_s0 &
run 1 aime2026 1 aime_s1 &
run 2 ifbench 0 ifbench_s0 &
run 3 ifbench 1 ifbench_s1 &
wait
python - << 'PY'
import json
from pathlib import Path
def load(path, task):
    return json.loads(Path(path).read_text())["tasks"][task]["items"]
def mean(xs):
    xs = [float(x) for x in xs]
    return round(sum(xs) / len(xs), 4) if xs else None
aime = load("results/aime_s0/__NAME__.json", "aime2026") + load("results/aime_s1/__NAME__.json", "aime2026")
bench = load("results/ifbench_s0/__NAME__.json", "ifbench") + load("results/ifbench_s1/__NAME__.json", "ifbench")
out = {"aime2026": {"accuracy": mean(x["correct"] for x in aime), "n_samples": len(aime),
                    "unfinished": round(1 - mean(x["finished"] for x in aime), 4)},
       "ifbench": {"strict": mean(x["strict"] for x in bench), "loose": mean(x["loose"] for x in bench),
                   "n": len(bench), "unfinished": round(1 - mean(x["finished"] for x in bench), 4)}}
Path("results/more_scores.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out), flush=True)
PY
"""

INDIC_WORK = r"""
export PYTHONPATH=/root/w
python -u -m spark_cpt.indic_letter_eval --model merge/hf-l0 --scripts /root/w/indic_scripts \
  --out results/indic --batch 8
results; log
"""

SFT_WORK = r"""
export PYTHONPATH=/root/w EVAL_THINKING=off
python -u -m spark_cpt.chat_eval --model merge/hf-l0 --name __NAME__ \
  --tasks indic_ifeval,indic_identity,flores_indic --batch 8 --out results/indic_sft || exit 1
results; log
"""


def code_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ["spark_cpt/chat_vector.py", "spark_cpt/chat_eval.py", "spark_cpt/indic_letter_eval.py",
                     "spark_cpt/i5_recheck.py"]:
            path = ROOT / name
            if path.exists():
                tar.add(path, arcname=name)
        init = io.BytesIO(b"")
        info = tarfile.TarInfo("spark_cpt/__init__.py")
        info.size = 0
        tar.addfile(info, init)
        script = ROOT / "Alternate direction/scripts/eval_indic_mcq.py"
        tar.add(script, arcname="indic_scripts/eval_indic_mcq.py")
        tar.add(ROOT / "terminus", arcname="terminus", filter=lambda item: None if "__pycache__" in item.name else item)
    return buf.getvalue()


def launch(ec2, user_data, itype, subnet, role, name="spark-sft-eval-more"):
    out = ec2.run_instances(
        ImageId=AMI, InstanceType=itype, KeyName=KEY, MinCount=1, MaxCount=1,
        NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG],
                            "AssociatePublicIpAddress": True}],
        BlockDeviceMappings=[{"DeviceName": "/dev/sda1",
                              "Ebs": {"VolumeSize": 200, "VolumeType": "gp3", "DeleteOnTermination": True}}],
        InstanceInitiatedShutdownBehavior="terminate", UserData=user_data,
        TagSpecifications=[{"ResourceType": "instance", "Tags": [
            {"Key": "Name", "Value": name},
            {"Key": "purpose", "Value": role}]}])
    inst = out["Instances"][0]
    print(f"launched {inst['InstanceId']} {itype} {subnet} {role} {time.strftime('%H:%M:%SZ', time.gmtime())}")
    return inst["InstanceId"]


def launch_types(ec2, user_data, types, role, name="spark-sft-eval-more"):
    for itype in types:
        for subnet in SUBNETS:
            try:
                return launch(ec2, user_data, itype, subnet, role, name=name)
            except botocore.exceptions.ClientError as error:
                print(f"{itype} {subnet}: {error.response['Error']['Code']}")
    return None


HF_SETUP = r"""#!/bin/bash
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
pip install -q transformers==4.57.1 tokenizers==0.22.2 huggingface_hub==0.36.2 datasets==4.8.5 fsspec==2026.2.0 pyarrow==25.0.1 numpy==2.2.6 safetensors==0.8.0 sentencepiece==0.2.3 protobuf==7.36.2 accelerate==1.15.0 langdetect immutabledict nltk absl-py emoji syllapy pydantic pydantic-settings httpx || exit 1
pip install -q --no-deps lm_eval==0.4.13 || exit 1
python -c "import nltk; nltk.download('punkt_tab', quiet=True); nltk.download('punkt', quiet=True)" || true
mkdir -p /root/w/results && cd /root/w
get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
get "__CODE__" code.tar.gz && tar xzf code.tar.gz
export HF_TOKEN=$(curl -sS -f "__TOKEN__") PYTHONPATH=/root/w HF_HUB_DISABLE_PROGRESS_BARS=1
ok=0
for i in $(seq 1 90); do curl -sS -f --retry 2 -o hf-l0.tar "__HF__" 2>/dev/null && ok=1 && break; rm -f hf-l0.tar; echo "model not ready $i"; sleep 20; done
[ "$ok" = 1 ] || exit 1
mkdir -p merge && tar xf hf-l0.tar -C merge && rm -f hf-l0.tar
__WORK__
date -u; echo ALL_DONE
results; log
shutdown -h now
"""


def singles():
    """One GPU for AIME and one for IFBench. Eight vCPUs are all the quota has left."""
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key, bucket=BUCKET: s3.generate_presigned_url(
        op, Params={"Bucket": bucket, "Key": key}, ExpiresIn=43200)
    prefix = "scratch/sfteval-20261128-u1192-more"
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/code.tar.gz", Body=code_tar())
    hf_key = f"{prefix}/hf-l0.tar"
    code = url("get_object", f"{prefix}/code.tar.gz")
    token = url("get_object", "scratch/eval-hf-token")
    hf = url("get_object", hf_key)
    put = url("put_object", hf_key)
    Path("/tmp/hf-put-url").write_text(put)
    os_chmod()

    def runner(role, work):
        text = (HF_SETUP.replace("__LOG__", url("put_object", f"{prefix}/{role}/sfteval.log"))
                .replace("__RESULTS__", url("put_object", f"{prefix}/{role}/results.tar.gz"))
                .replace("__CODE__", code).replace("__TOKEN__", token).replace("__HF__", hf)
                .replace("__WORK__", work))
        key = f"{prefix}/{role}/runner.sh"
        s3.put_object(Bucket=BUCKET, Key=key, Body=text.encode())
        return ('#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                f'"{url("get_object", key)}" && bash /root/runner.sh\n')

    aime = ("CUDA_VISIBLE_DEVICES=0 python -u -m spark_cpt.chat_eval --model merge/hf-l0 "
            f"--name {NAME} --tasks aime2026 --batch 4 --out results/aime")
    ifbench = ("git clone --depth 1 https://github.com/allenai/IFBench.git /root/w/IFBench || exit 1\n"
               "export PYTHONPATH=/root/w/IFBench:/root/w IFBENCH_ROOT=/root/w/IFBench\n"
               "CUDA_VISIBLE_DEVICES=0 python -u -m spark_cpt.chat_eval --model merge/hf-l0 "
               f"--name {NAME} --tasks ifbench --batch 4 --out results/ifbench")
    first = launch_types(ec2, runner("aime", aime), ["g5.xlarge", "g5.2xlarge"], "aime")
    second = launch_types(ec2, runner("ifbench", ifbench), ["g5.xlarge", "g5.2xlarge"], "ifbench")
    if first is None or second is None:
        raise SystemExit(f"capacity short: aime={first} ifbench={second}")


def os_chmod():
    import os
    os.chmod("/tmp/hf-put-url", 0o600)


def launch_indic(weights, name, prefix, hours):
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key, bucket=BUCKET: s3.generate_presigned_url(
        op, Params={"Bucket": bucket, "Key": key}, ExpiresIn=43200)
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/code.tar.gz", Body=code_tar())
    downloads = "\n".join(f'get "{url("get_object", f"{REF}/{d}/{f}")}" {d}/{f}' for d in DIRS for f in DIR_FILES)
    token = url("get_object", "scratch/eval-hf-token")
    code = url("get_object", f"{prefix}/code.tar.gz")
    text = (SETUP.replace("__HOURS_MIN__", str(int(hours * 60)))
            .replace("__LOG__", url("put_object", f"{prefix}/indic/sfteval.log"))
            .replace("__RESULTS__", url("put_object", f"{prefix}/indic/results.tar.gz"))
            .replace("__CODE__", code).replace("__TOKEN__", token)
            .replace("__WEIGHTS__", url("get_object", weights, WEIGHTS_BUCKET))
            .replace("__DOWNLOADS__", downloads).replace("__WORK__", INDIC_WORK)
            .replace("__NAME__", name))
    key = f"{prefix}/indic/runner.sh"
    s3.put_object(Bucket=BUCKET, Key=key, Body=text.encode())
    user_data = ('#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                 f'"{url("get_object", key)}" && bash /root/runner.sh\n')
    ident = launch_types(ec2, user_data, ["g5.2xlarge", "g5.4xlarge"], "indic-letter",
                         name="spark-sft-eval-indic")
    if ident is None:
        raise SystemExit("no capacity for Indic letter eval")


def launch_indic_sft(weights, name, prefix, hours):
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key, bucket=BUCKET: s3.generate_presigned_url(
        op, Params={"Bucket": bucket, "Key": key}, ExpiresIn=43200)
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/code.tar.gz", Body=code_tar())
    downloads = "\n".join(f'get "{url("get_object", f"{REF}/{d}/{f}")}" {d}/{f}' for d in DIRS for f in DIR_FILES)
    token = url("get_object", "scratch/eval-hf-token")
    code = url("get_object", f"{prefix}/code.tar.gz")
    text = (SETUP.replace("__HOURS_MIN__", str(int(hours * 60)))
            .replace("__LOG__", url("put_object", f"{prefix}/indic-sft/sfteval.log"))
            .replace("__RESULTS__", url("put_object", f"{prefix}/indic-sft/results.tar.gz"))
            .replace("__CODE__", code).replace("__TOKEN__", token)
            .replace("__WEIGHTS__", url("get_object", weights, WEIGHTS_BUCKET))
            .replace("__DOWNLOADS__", downloads).replace("__WORK__", SFT_WORK)
            .replace("__NAME__", name))
    key = f"{prefix}/indic-sft/runner.sh"
    s3.put_object(Bucket=BUCKET, Key=key, Body=text.encode())
    user_data = ('#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                 f'"{url("get_object", key)}" && bash /root/runner.sh\n')
    ident = launch_types(ec2, user_data, ["g5.2xlarge", "g5.xlarge", "g5.4xlarge"], "indic-sft",
                         name="spark-sft-eval-indic-sft")
    if ident is None:
        raise SystemExit("no capacity for Indic SFT eval")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["indic", "indic-sft", "all"], default="indic")
    parser.add_argument("--weights", default="spark-cpt/scratch/sft-v1-s16384-u960.pt")
    parser.add_argument("--name", default="sft_v1_s16384_u960")
    parser.add_argument("--prefix", default="scratch/sfteval-20261129-u960-indic")
    parser.add_argument("--hours", type=float, default=6)
    args = parser.parse_args()
    if args.only == "indic":
        launch_indic(args.weights, args.name, args.prefix, args.hours)
        return
    if args.only == "indic-sft":
        launch_indic_sft(args.weights, args.name, args.prefix, args.hours)
        return
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key, bucket=BUCKET: s3.generate_presigned_url(
        op, Params={"Bucket": bucket, "Key": key}, ExpiresIn=43200)
    prefix = args.prefix
    s3.put_object(Bucket=BUCKET, Key=f"{prefix}/code.tar.gz", Body=code_tar())
    downloads = "\n".join(f'get "{url("get_object", f"{REF}/{d}/{f}")}" {d}/{f}' for d in DIRS for f in DIR_FILES)
    weights = url("get_object", args.weights, WEIGHTS_BUCKET)
    token = url("get_object", "scratch/eval-hf-token")
    code = url("get_object", f"{prefix}/code.tar.gz")

    def runner(role, work):
        text = (SETUP.replace("__HOURS_MIN__", str(int(args.hours * 60)))
                .replace("__LOG__", url("put_object", f"{prefix}/{role}/sfteval.log"))
                .replace("__RESULTS__", url("put_object", f"{prefix}/{role}/results.tar.gz"))
                .replace("__CODE__", code).replace("__TOKEN__", token).replace("__WEIGHTS__", weights)
                .replace("__DOWNLOADS__", downloads).replace("__WORK__", work).replace("__NAME__", args.name))
        key = f"{prefix}/{role}/runner.sh"
        s3.put_object(Bucket=BUCKET, Key=key, Body=text.encode())
        return ('#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                f'"{url("get_object", key)}" && bash /root/runner.sh\n')

    gen = launch_types(ec2, runner("gen", GEN_WORK), ["g5.12xlarge", "g5.24xlarge"], "aime-ifbench")
    indic = launch_types(ec2, runner("indic", INDIC_WORK), ["g5.2xlarge", "g5.4xlarge"], "indic-letter",
                         name="spark-sft-eval-indic")
    if gen is None or indic is None:
        raise SystemExit(f"capacity short: gen={gen} indic={indic}")


if __name__ == "__main__":
    main()
