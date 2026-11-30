"""One A10G for checkpoint 3120.

MMLU-Pro and MMLU-Indic: thinking low, every letter-grid language, 16,384 window.
GSM8K and GSM8K-Indic: thinking high, 16,384 window, full test. vLLM. The instance
terminates itself after the results are uploaded. Does not touch the trainer.
"""
import io
from pathlib import Path
import tarfile
import time

import boto3
import botocore.exceptions

from spark_cpt.launch_sft_eval import AMI, BUCKET, DIRS, DIR_FILES, KEY, REF, SG, SUBNETS

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "scratch/sfteval-20261130-u3120"
LANGS = "en,hi,bn,ta,te,mr,gu,kn"
NAME = "sft_v1_s16384_u3120"

SETUP = r"""#!/bin/bash
set -u
export HOME=/root
exec >> /var/log/sfteval.log 2>&1
shutdown -h +2160
log() { curl -sS -f --retry 5 --retry-all-errors -T /var/log/sfteval.log "__LOG__" -o /dev/null || true; }
results() { cd /root/w && tar czf /tmp/results.tar.gz results 2>/dev/null; curl -sS -f --retry 5 --retry-all-errors -T /tmp/results.tar.gz "__RESULTS__" -o /dev/null || true; }
trap 'results; log; shutdown -h now' EXIT
date -u; nvidia-smi
echo '{"checkpoint":"sft_v1_s16384_ce/ckpt-0003120","mmlu_reasoning":"low","mmlu_window":16384,"mmlu_langs":"__LANGS__","gsm_reasoning":"high","gsm_window":16384,"gsm_n":1319}'
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv venv /opt/vllm --python 3.12
uv pip install --python /opt/vllm/bin/python "vllm==0.32.0" || exit 1
git clone --depth 1 https://github.com/XHToken/Spark-plugin.git /opt/Spark-plugin || exit 1
uv pip install --python /opt/vllm/bin/python -e /opt/Spark-plugin --no-deps || exit 1
uv pip install --python /opt/vllm/bin/python 'datasets' 'safetensors' || exit 1
mkdir -p /root/w/results && cd /root/w
get() { mkdir -p "$(dirname "$2")"; curl -sS -f --retry 10 --retry-all-errors -o "$2" "$1"; }
get "__CODE__" code.tar.gz && tar xzf code.tar.gz
export HF_TOKEN=$(curl -sS -f "__TOKEN__" || true)
export PYTHONPATH=/root/w HF_HUB_DISABLE_PROGRESS_BARS=1
( ok=0; for i in $(seq 1 360); do curl -sS -f --retry 2 -o sft.pt "__WEIGHTS__" && ok=1 && break; rm -f sft.pt; echo "weights not ready $i"; sleep 30; done; [ "$ok" = 1 ] ) &
weights_pid=$!
__DOWNLOADS__
wait "$weights_pid" || exit 1
/opt/vllm/bin/python -u -m spark_cpt.chat_vector --cpt sft.pt --base base-65k-v5 --post post-65k-v5 --lambdas 0 --hf --out merge || exit 1
rm -f sft.pt merge/*.pt
export PATH="/opt/vllm/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
DEBIAN_FRONTEND=noninteractive apt-get update -y && DEBIAN_FRONTEND=noninteractive apt-get install -y ninja-build || exit 1
MMLU_REASONING=low MMLU_THINK_NEW=16384 MMLU_VLLM_LEN=16384 \
  /opt/vllm/bin/python -u -m spark_cpt.indic_letter_eval --model merge/hf-l0 --scripts /root/w/indic_scripts \
  --out results/indic --thinking --engine vllm --only mmlu_pro_indic,mmlu_indic --langs __LANGS__ \
  --name __NAME__ || exit 1
results; log
GSM_THINK_NEW=16384 GSM_FINISH=0 GSM_N=1319 EVAL_VLLM_LEN=16384 EVAL_CONTEXT=16384 EVAL_THINKING=high \
  /opt/vllm/bin/python -u -m spark_cpt.chat_eval --model merge/hf-l0 --name __NAME__ \
  --tasks gsm8k_think,gsm8k_indic_think --engine vllm --out results/g0 || exit 1
date -u; echo ALL_DONE
results; log
shutdown -h now
"""


def code_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        init = io.BytesIO(b"")
        info = tarfile.TarInfo("spark_cpt/__init__.py")
        info.size = 0
        tar.addfile(info, init)
        for name in ("spark_cpt/indic_letter_eval.py", "spark_cpt/chat_eval.py", "spark_cpt/chat_vector.py"):
            tar.add(ROOT / name, arcname=name)
        tar.add(ROOT / "Alternate direction/scripts/eval_indic_mcq.py", arcname="indic_scripts/eval_indic_mcq.py")
        tar.add(ROOT / "terminus", arcname="terminus",
                filter=lambda item: None if "__pycache__" in item.name or item.name.endswith(".pyc") else item)
    return buf.getvalue()


def main():
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    url = lambda op, key: s3.generate_presigned_url(
        op, Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=7 * 24 * 3600)
    s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/code.tar.gz", Body=code_tar())
    downloads = "\n".join(
        f'get "{url("get_object", f"{REF}/{folder}/{name}")}" {folder}/{name}'
        for folder in DIRS for name in DIR_FILES)
    text = (SETUP.replace("__LOG__", url("put_object", f"{PREFIX}/sfteval.log"))
            .replace("__RESULTS__", url("put_object", f"{PREFIX}/results.tar.gz"))
            .replace("__CODE__", url("get_object", f"{PREFIX}/code.tar.gz"))
            .replace("__TOKEN__", url("get_object", "scratch/eval-hf-token"))
            .replace("__WEIGHTS__", url("get_object", f"{PREFIX}/sft.pt"))
            .replace("__DOWNLOADS__", downloads)
            .replace("__LANGS__", LANGS)
            .replace("__NAME__", NAME))
    s3.put_object(Bucket=BUCKET, Key=f"{PREFIX}/runner.sh", Body=text.encode())
    user_data = ('#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                 f'"{url("get_object", f"{PREFIX}/runner.sh")}" && bash /root/runner.sh\n')
    Path("/tmp/u3120-put.url").write_text(url("put_object", f"{PREFIX}/sft.pt"))
    Path("/tmp/u3120-put.url").chmod(0o600)
    inst = None
    for itype in ("g5.2xlarge", "g5.4xlarge"):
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
                        {"Key": "Name", "Value": "spark-sft-eval-u3120"},
                        {"Key": "purpose", "Value": "u3120-mmlu-low-gsm-high"}]}])
                inst = out["Instances"][0]["InstanceId"]
                print(f"launched {inst} {itype} {subnet} {time.strftime('%H:%M:%SZ', time.gmtime())}")
                break
            except botocore.exceptions.ClientError as error:
                print(f"{itype} {subnet}: {error.response['Error']['Code']}")
        if inst:
            break
    if not inst:
        raise SystemExit("no capacity")


if __name__ == "__main__":
    main()
