from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math500_turbo import launch_suites as base

base.PREFIX = "scratch/spark-nothink-pass4-ckpt720-cap8k-20261130"
base.CHECKPOINT_KEY = "scratch/sft-v1-s32768-ce-ckpt720/model.safetensors"
base.SUITES = ("math", "mmlu_pro", "mmlu_indic", "gsm", "reasoning")
base.RUNNER = base.RUNNER.replace("remote_benchmarks.py", "remote_passk.py")
base.RUNNER = base.RUNNER.replace(
    "datasets safetensors immutabledict",
    'datasets safetensors "math-verify[antlr4_13_2]" immutabledict',
)
base.RUNNER = base.RUNNER.replace(
    "export DONE_PUT_URL=__DONE_PUT_URL__",
    "export DONE_PUT_URL=__DONE_PUT_URL__\nexport EXPECTED_UPDATE=720",
)
base.RUNNER = base.RUNNER.replace(
    "mkdir -p /root/w/results /root/w/reference",
    "mkdir -p /root/w/results /root/w/reference /root/w/model",
)
base.RUNNER = base.RUNNER.replace(
    "aria2c --allow-overwrite=true --auto-file-renaming=false --max-connection-per-server=16 --split=16 \\\n  --min-split-size=16M --summary-interval=30 --console-log-level=warn --out=sft.pt __CHECKPOINT_URL__ &",
    "( ok=0; for i in $(seq 1 120); do get __CHECKPOINT_URL__ model/model.safetensors && ok=1 && break; sleep 30; done; [ \"$ok\" = 1 ] ) &",
)


def code_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        here = Path(__file__).resolve().parent
        for name in ("remote_passk.py", "remote_eval.py", "engine_config.json"):
            tar.add(here / name, arcname=name)
        for name in ("chat_eval.py", "indic_letter_eval.py", "i5_recheck.py", "i5_translate.py", "rl_rewards.py", "identity_filter.py", "target_language.py", "translate_bakeoff.py"):
            tar.add(base.ROOT / "spark_cpt" / name, arcname=f"spark_cpt/{name}")
        tar.add(base.ROOT / "Alternate direction/scripts/eval_indic_mcq.py", arcname="indic_scripts/eval_indic_mcq.py")
        init = io.BytesIO(b"")
        info = tarfile.TarInfo("spark_cpt/__init__.py")
        info.size = 0
        tar.addfile(info, init)
    return buffer.getvalue()


def launch(args) -> None:
    aws = base.session()
    s3, ec2 = aws.client("s3"), aws.client("ec2")
    existing = ec2.describe_instances(Filters=[
        {"Name": "tag:ci1-spark-high-prefix", "Values": [args.prefix]},
        {"Name": "instance-state-name", "Values": ["pending", "running"]},
    ])
    if any(r["Instances"] for r in existing["Reservations"]):
        raise RuntimeError("active instances already use this prefix")
    try:
        checkpoint = s3.head_object(Bucket=base.BUCKET, Key=base.CHECKPOINT_KEY)
    except Exception:
        checkpoint = {"ETag": '"pending"'}
    s3.put_object(Bucket=base.BUCKET, Key=f"{args.prefix}/code.tar.gz", Body=code_tar())
    for name in base.HF_FILES:
        s3.copy_object(
            Bucket=base.BUCKET,
            Key=f"{args.prefix}/reference/{name}",
            CopySource={"Bucket": base.BUCKET, "Key": f"{base.REFERENCE_PREFIX}/{name}"},
        )
    launched = {}
    for suite in args.suites.split(","):
        launched[suite] = base.launch_suite(s3, ec2, args.prefix, suite, checkpoint)
    print(json.dumps({"launch_complete": launched, "prefix": args.prefix}), flush=True)


base.code_tar = code_tar
base.launch = launch


if __name__ == "__main__":
    base.main()
