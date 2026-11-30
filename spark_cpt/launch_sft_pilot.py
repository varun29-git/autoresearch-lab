"""Overnight SFT pilot on one 4xL40S VM: plain cross-entropy vs cross-entropy + teacher.

Both arms start from the CPT checkpoint and read the same packed rows in the same order
(2 GPUs each, ``train.py --portable``). The teacher arm distills post-trained Spark
(65K transplant) into the English agentic sources only. Data is a byte-budgeted head of
every English SFT source (``en_sft`` quotas) and of every rechecked Indic SFT source,
rendered at an 8192-token cap and packed into one 8192 stage. At ``--train-until`` both
arms stop; the largest update both saved, and one near its half, are exported and scored
with ``chat_eval`` (one GPU each). Results, events and logs go to ``<prefix>/``; the VM
powers off on exit or at ``--hours``.
"""
import argparse
import datetime
import io
import json
import re
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import boto3

from spark_cpt.en_sft import SOURCES
from spark_cpt.launch_chatvec_eval import AMI, KEY, SG, SUBNETS

ROOT = Path(__file__).resolve().parent.parent
MODELS = ("sias-indic-pipeline", "scratch/chatvec-20261126")
DATA = "nemotron-training-data-us-east-1"
EN = "spark-cpt/sft-en-20261126/records/"
INDIC = "spark-cpt/bodhan-i5-20261122/recheck2-20261126/train/"
HF_FILES = ("chat_template.jinja", "config.json", "configuration_spark.py", "generation_config.json",
            "modeling_spark.py", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
            "transplant.json")
SKIP = {"en_toucan"}
FA = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/"
      "flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl")

RUNNER = r"""#!/bin/bash
set -u
export HOME=/root
exec >> /var/log/pilot.log 2>&1
shutdown -h +__MINUTES__
put() { curl -sS -f --retry 5 --retry-all-errors -T "$1" "$2" -o /dev/null || true; }
get() { curl -sS -f --retry 10 --retry-all-errors "${@:3}" -o "$2" "$1"; }
status() { { date -u; cat /data/STAGE 2>/dev/null; for r in ce kd; do echo "== $r"; tail -n 2 /data/runs/$r.out 2>/dev/null | cut -c1-600; done;
            nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader; } > /tmp/status.txt; put /tmp/status.txt "__STATUS__"; put /var/log/pilot.log "__LOG__"; }
finish() { cd /data && tar czf /tmp/results.tar.gz results pick.json mix.json packed/plan.json render/*.summary.json runs/*/events.jsonl runs/*/contract.json runs/*.out 2>/dev/null; put /tmp/results.tar.gz "__RESULTS__"; status; }
trap 'finish; shutdown -h now' EXIT
stage() { echo "$1" > /data/STAGE; date -u; echo "STAGE $1"; status; }
date -u; nvidia-smi --query-gpu=name,memory.total --format=csv
DEV=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/{print $1; exit}')
mkdir -p /data; if [ -n "$DEV" ]; then mkfs.ext4 -q -F "$DEV" && mount "$DEV" /data; fi; df -h /data
cd /data; mkdir -p base post rec render results runs code hf
stage setup
( set -e; python3 -m venv /root/venv; . /root/venv/bin/activate; pip install -q --upgrade pip
  pip install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
  pip install -q "__FA__" || echo "flash-attn wheel failed; per-document SDPA"
  pip install -q transformers==4.57.1 tokenizers==0.22.2 huggingface_hub==0.36.2 datasets==4.8.5 fsspec==2026.2.0 pyarrow==25.0.1 numpy==2.2.6 safetensors==0.8.0 sentencepiece==0.2.3 protobuf==7.36.2 accelerate==1.15.0 orjson langdetect immutabledict nltk
  pip install -q --no-deps lm_eval==0.4.13
  touch /data/ENV_OK ) > /data/env.log 2>&1 &
ENVJOB=$!
get "__CODE__" code.tar.gz && tar xzf code.tar.gz -C code || exit 1
__DOWNLOADS__
wait $ENVJOB; [ -f /data/ENV_OK ] || { tail -n 30 /data/env.log; exit 1; }
. /root/venv/bin/activate
export PYTHONPATH=/data/code HF_TOKEN=$(curl -sS -f "__TOKEN__") OMP_NUM_THREADS=1
python -c "import torch; print(torch.__version__, torch.cuda.device_count())" || exit 1
python -c "import flash_attn; print('flash_attn', flash_attn.__version__)" || echo "no flash_attn"
for f in rec/*.part; do sed '$d' "$f" > "${f%.part}.jsonl" && rm "$f"; done
mkdir -p rec/split && for f in rec/*.jsonl; do split -C 24m -d -a 3 --additional-suffix=.jsonl "$f" "rec/split/$(basename "$f" .jsonl)-"; done
stage render
ls rec/split/*.jsonl | xargs -P 46 -I{} sh -c 'n=$(basename {} .jsonl); python -m spark_cpt.sft_render {} --template post/chat_template.jinja --tokenizer post/tokenizer.json --max-tokens 8192 --out render/$n.jsonl > render/$n.summary.json 2> render/$n.err || echo "RENDER FAILED $n"'
python - <<'EOF' || exit 1
import json, glob
from spark_cpt.en_sft import SOURCES
sources = set()
for path in glob.glob("render/*.summary.json"):
    sources |= {key.split(":")[1] for key in json.load(open(path)) if key.startswith("keep:")}
mix = {s: {"category": SOURCES[s][4] if s in SOURCES else "indic", "weight": 1.0} for s in sorted(sources)}
json.dump(mix, open("mix.json", "w"), indent=1); print(json.dumps(mix))
EOF
stage pack
python -m spark_cpt.sft_pack render/*.jsonl --out packed --stages 8192:1.0 --tokenizer post/tokenizer.json --global-slots 524288 --workers 40 --mix mix.json --seed spark-sft-pilot | tail -n 40 || exit 1
python - <<'EOF' || exit 1
import torch
c = torch.load("ckpt.pt", map_location="cpu", mmap=True, weights_only=False)
torch.save({"model": c["model"], "state": c["state"], "contract": c["contract"]}, "cpt-model.pt"); print(c["state"])
EOF
rm -f ckpt.pt
SHA=$(sha256sum post/tokenizer.json | cut -d' ' -f1)
COMMON="--receipts packed/stage-8192/receipts --data-root packed/stage-8192/shards --init base --continue-from cpt-model.pt --weights-only --tokenizer post/tokenizer.json --tokenizer-sha256 $SHA --peak-lr __LR__ --warmup-tokens 5000000 --global-slots 524288 --microbatch 1 --block-sequences 512 --portable --activation-checkpointing --checkpoint-interval __EVERY__ --milestone-interval __EVERY__ --seed spark-sft-pilot --skip-data-hashes"
stage train
CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node 2 --master_port 29500 -m spark_cpt.train $COMMON --output runs/ce > runs/ce.out 2>&1 &
CE=$!
CUDA_VISIBLE_DEVICES=2,3 torchrun --nproc_per_node 2 --master_port 29501 -m spark_cpt.train $COMMON --output runs/kd --teacher post --teacher-sources __TEACH__ > runs/kd.out 2>&1 &
KD=$!
while kill -0 $CE 2>/dev/null || kill -0 $KD 2>/dev/null; do
  if [ $(date +%s) -ge __UNTIL__ ]; then touch runs/ce/STOP runs/kd/STOP; fi
  status; sleep 300
done
wait $CE; echo "ce exit $?"; wait $KD; echo "kd exit $?"
stage export
python - <<'EOF' || exit 1
import glob, json, re, shutil
from pathlib import Path
import torch
from safetensors.torch import save_file
from spark_cpt.chat_vector import CONFIG, to_spark
from terminus.spark import spark_x26_1_7b_config
updates = lambda run: {int(re.search(r"model-(\d+)", p).group(1)) for p in glob.glob(f"runs/{run}/model-*.pt")}
common = sorted(updates("ce") & updates("kd"))
final = common[-1]; mid = min(common, key=lambda u: abs(u - final / 2))
json.dump({"common": common, "final": final, "mid": mid}, open("pick.json", "w")); print("pick", final, mid)
config = spark_x26_1_7b_config(**CONFIG)
for run in ("ce", "kd"):
    for tag, update in (("final", final), ("mid", mid)):
        out = Path(f"hf/{run}-{tag}"); out.mkdir(parents=True, exist_ok=True)
        state = torch.load(f"runs/{run}/model-{update:07d}.pt", map_location="cpu", weights_only=False)["model"]
        save_file(to_spark(state, config), str(out / "model.safetensors"), metadata={"format": "pt"})
        for name in ("chat_template.jinja", "config.json", "configuration_spark.py", "generation_config.json",
                     "modeling_spark.py", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json"):
            shutil.copy2(f"post/{name}", out / name)
EOF
stage score
i=0; for n in ce-final kd-final ce-mid kd-mid; do
  CUDA_VISIBLE_DEVICES=$i python -u -m spark_cpt.chat_eval --model hf/$n --name $n --out results > results/$n.log 2>&1 &
  i=$((i+1)); done
wait
put hf/ce-final/model.safetensors "__HF_CE__"; put hf/kd-final/model.safetensors "__HF_KD__"
stage done
"""


def code_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for folder in ("spark_cpt", "terminus", "production"):
            for path in sorted((ROOT / folder).rglob("*.py")):
                if "__pycache__" not in path.parts:
                    tar.add(path, arcname=str(path.relative_to(ROOT)))
    return buf.getvalue()


def listing(s3, bucket, prefix):
    files = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        files += [(item["Key"], item["Size"]) for item in page.get("Contents", []) if item["Key"].endswith(".jsonl")]
    return sorted(files)


def take(files, budget):
    """Whole files in order while the byte budget lasts, then a head range of the next one."""
    picks = []
    for key, size in files:
        if budget <= 0: break
        picks.append((key, min(size, budget), size)); budget -= size
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--prefix", default="scratch/sft-pilot-20261127")
    parser.add_argument("--train-until", required=True, help="UTC time the arms stop, e.g. 2026-11-27T01:20")
    parser.add_argument("--hours", type=float, default=9, help="hard power-off")
    parser.add_argument("--en-bytes-per-mtoken", type=int, default=100_000, help="English bytes per million quota tokens")
    parser.add_argument("--indic-bytes", type=int, default=100 << 20, help="bytes per Indic source")
    parser.add_argument("--lr", default="2e-5")
    parser.add_argument("--every", type=int, default=25, help="updates between saved models")
    parser.add_argument("--type", default="g6e.12xlarge")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    until = int(datetime.datetime.fromisoformat(args.train_until).replace(tzinfo=datetime.timezone.utc).timestamp())
    session = boto3.Session(profile_name="codex-deploy", region_name="us-east-1")
    s3, ec2 = session.client("s3"), session.client("ec2")
    bucket = MODELS[0]
    url = lambda op, b, key: s3.generate_presigned_url(op, Params={"Bucket": b, "Key": key}, ExpiresIn=86400)

    english = defaultdict(list)
    for key, size in listing(s3, DATA, EN):
        source = re.match(r"(en_\w+?)-\d+\.jsonl$", key.rsplit("/", 1)[1])
        if source: english[source.group(1)].append((key, size))
    indic = defaultdict(list)
    for key, size in listing(s3, DATA, INDIC):
        source = re.match(r"shard-[\d.]+-(.+)-\d+-\d+\.jsonl$", key.rsplit("/", 1)[1])
        if source: indic[source.group(1)].append((key, size))
    picks = []
    for source, files in sorted(english.items()):
        if source in SKIP or source not in SOURCES or SOURCES[source][4] == "long": continue
        picks += take(files, SOURCES[source][2] * args.en_bytes_per_mtoken)
    for source, files in sorted(indic.items()):
        picks += take(files, args.indic_bytes)
    teach = sorted(s for s, spec in SOURCES.items() if spec[4] == "agentic" and s not in SKIP)

    downloads = [f'get "{url("get_object", bucket, f"{MODELS[1]}/ckpt.pt")}" ckpt.pt || exit 1']
    for folder, name in (("base-65k-v5", "base"), ("post-65k-v5", "post")):
        for f in HF_FILES + ("model.safetensors",):
            downloads.append(f'get "{url("get_object", bucket, f"{MODELS[1]}/{folder}/{f}")}" {name}/{f} || exit 1')
    for number, (key, length, size) in enumerate(picks):
        name = re.sub(r"[^\w.-]", "_", key.rsplit("/", 1)[1].removesuffix(".jsonl"))
        partial = length < size
        target = f"rec/{name}.{'part' if partial else 'jsonl'}"
        extra = f" -r 0-{length - 1}" if partial else ""
        downloads.append(f'get "{url("get_object", DATA, key)}" {target}{extra} &')
        if number % 16 == 15: downloads.append("wait")
    downloads.append("wait")
    runner = RUNNER
    for name, value in {
            "__MINUTES__": str(int(args.hours * 60)), "__FA__": FA, "__LR__": args.lr, "__EVERY__": str(args.every),
            "__UNTIL__": str(until), "__TEACH__": ",".join(teach),
            "__CODE__": url("get_object", bucket, f"{args.prefix}/code.tar.gz"),
            "__TOKEN__": url("get_object", bucket, "scratch/eval-hf-token"),
            "__STATUS__": url("put_object", bucket, f"{args.prefix}/status.txt"),
            "__LOG__": url("put_object", bucket, f"{args.prefix}/pilot.log"),
            "__RESULTS__": url("put_object", bucket, f"{args.prefix}/results.tar.gz"),
            "__HF_CE__": url("put_object", bucket, f"{args.prefix}/hf-ce-final/model.safetensors"),
            "__HF_KD__": url("put_object", bucket, f"{args.prefix}/hf-kd-final/model.safetensors"),
            "__DOWNLOADS__": "\n".join(downloads)}.items():
        runner = runner.replace(name, value)
    en_bytes = sum(l for k, l, _ in picks if k.startswith(EN)); in_bytes = sum(l for k, l, _ in picks if k.startswith(INDIC))
    print(json.dumps({"files": len(picks), "english_gb": round(en_bytes / 1e9, 2), "indic_gb": round(in_bytes / 1e9, 2),
                      "teacher_sources": teach, "train_until": args.train_until, "hours": args.hours}, indent=1))
    if args.dry_run:
        Path("/tmp/sft-pilot-runner.sh").write_text(runner); return
    s3.put_object(Bucket=bucket, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    s3.put_object(Bucket=bucket, Key=f"{args.prefix}/runner.sh", Body=runner.encode())
    user_data = (f'#!/bin/bash\ncurl -sS -f --retry 10 -o /root/runner.sh '
                 f'"{url("get_object", bucket, f"{args.prefix}/runner.sh")}" && bash /root/runner.sh\n')
    for subnet in SUBNETS:
        try:
            inst = ec2.run_instances(
                ImageId=AMI, InstanceType=args.type, KeyName=KEY, MinCount=1, MaxCount=1,
                NetworkInterfaces=[{"DeviceIndex": 0, "SubnetId": subnet, "Groups": [SG], "AssociatePublicIpAddress": True}],
                BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 150, "VolumeType": "gp3",
                                                                       "DeleteOnTermination": True}}],
                InstanceInitiatedShutdownBehavior="terminate", UserData=user_data,
                TagSpecifications=[{"ResourceType": "instance", "Tags": [
                    {"Key": "Name", "Value": "spark-sft-pilot-20261127"}, {"Key": "purpose", "Value": "sft-teacher-pilot"}]}],
            )["Instances"][0]
            print(f"{inst['InstanceId']} {args.type} {subnet} {time.strftime('%H:%M:%SZ', time.gmtime())}")
            return
        except ec2.exceptions.ClientError as error:
            print(f"{subnet}: {error.response['Error']['Code']}")
    print("no capacity")


if __name__ == "__main__":
    main()
