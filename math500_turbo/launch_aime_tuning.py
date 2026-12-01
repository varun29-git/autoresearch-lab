from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from math500_turbo import launch_suites as base

base.RUNNER = base.RUNNER.replace("remote_benchmarks.py", "remote_aime_tuning.py")
base.RUNNER = base.RUNNER.replace(
    "datasets safetensors immutabledict",
    'datasets safetensors "math-verify[antlr4_13_2]" immutabledict',
)
base.RUNNER = base.RUNNER.replace(
    "mkdir -p /root/w/results /root/w/reference",
    "mkdir -p /root/w/results /root/w/reference /root/w/model",
)
base.RUNNER = base.RUNNER.replace(
    "aria2c --allow-overwrite=true --auto-file-renaming=false --max-connection-per-server=16 --split=16 \\\n  --min-split-size=16M --summary-interval=30 --console-log-level=warn --out=sft.pt __CHECKPOINT_URL__ &",
    "( ok=0; for i in $(seq 1 120); do get __CHECKPOINT_URL__ model/model.safetensors && ok=1 && break; sleep 30; done; [ \"$ok\" = 1 ] ) &",
)
base.RUNNER = base.RUNNER.replace(
    "export DONE_PUT_URL=__DONE_PUT_URL__",
    "export DONE_PUT_URL=__DONE_PUT_URL__\nexport EXPECTED_UPDATE=720",
)

ARMS = {
    "greedy": {"AIME_TEMPERATURE": "0", "AIME_TOP_P": "1", "AIME_THINKING": "off"},
    "cool03": {"AIME_TEMPERATURE": "0.3", "AIME_TOP_P": "0.95", "AIME_THINKING": "off"},
    "warm06": {"AIME_TEMPERATURE": "0.6", "AIME_TOP_P": "0.95", "AIME_THINKING": "off"},
    "high_greedy": {"AIME_TEMPERATURE": "0", "AIME_TOP_P": "1", "AIME_THINKING": "high"},
}
base.CHECKPOINT_KEY = "scratch/sft-v1-s32768-ce-ckpt720/model.safetensors"
base.SUITES = tuple(ARMS)
base.RUNNER = base.RUNNER.replace("remote_passk.py", "remote_aime_tuning.py")
base.RUNNER = base.RUNNER.replace(
    "apt-get update -y\napt-get install -y aria2 ninja-build",
    'ok=0\nfor attempt in 1 2 3 4 5 6 7 8 9 10; do\n  if apt-get update -y && apt-get install -y aria2 ninja-build; then ok=1; break; fi\n  sleep 30\ndone\n[ "$ok" = 1 ]',
)


def code_tar() -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        here = Path(__file__).resolve().parent
        for name in ("remote_aime_tuning.py", "remote_eval.py", "engine_config.json"):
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
    checkpoint = s3.head_object(Bucket=base.BUCKET, Key=base.CHECKPOINT_KEY)
    original_runner = base.RUNNER
    for arm in args.suites.split(","):
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        prefix = f"scratch/aime-tuning-ckpt720-{arm}-20261201"
        existing = ec2.describe_instances(Filters=[
            {"Name": "tag:ci1-spark-high-prefix", "Values": [prefix]},
            {"Name": "instance-state-name", "Values": ["pending", "running"]},
        ])
        if any(r["Instances"] for r in existing["Reservations"]):
            raise RuntimeError(f"active instances already use {prefix}")
        environment = dict(ARMS[arm], AIME_ARM=arm)
        exports = "\n".join(f"export {key}={value}" for key, value in environment.items())
        base.RUNNER = original_runner.replace("export EXPECTED_UPDATE=720", f"export EXPECTED_UPDATE=720\n{exports}")
        s3.put_object(Bucket=base.BUCKET, Key=f"{prefix}/code.tar.gz", Body=code_tar())
        for name in base.HF_FILES:
            s3.copy_object(
                Bucket=base.BUCKET,
                Key=f"{prefix}/reference/{name}",
                CopySource={"Bucket": base.BUCKET, "Key": f"{base.REFERENCE_PREFIX}/{name}"},
            )
        instance_id = base.launch_suite(s3, ec2, prefix, "reasoning", checkpoint)
        print(json.dumps({"arm": arm, "instance": instance_id, "prefix": prefix}), flush=True)
    base.RUNNER = original_runner


base.code_tar = code_tar
base.launch = launch


if __name__ == "__main__":
    base.main()
