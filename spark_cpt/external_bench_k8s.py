"""Kubernetes job that waits for the main benchmark, then runs external models.

English models run English suites; Indic models run Indic suites. The job is
created suspended and can be unsuspended once the benchmark is close to done.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

NAME = "terminus-external-bench"
BENCH_JOB = "terminus-bench-20261209"
ANTIDOOM_WORKDIR = "/data/antidoom_v3_20261208"
BENCH_ROOT = "/data/terminus_bench_20261209"
S3_PREFIX = "s3://sias-indic-pipeline/scratch/terminus-bench-20261209"

RUN = r'''
set -euo pipefail
export WORKDIR="$ANTIDOOM_WORKDIR"
export BENCH_ROOT="$BENCH_ROOT"
export PYTHONPATH="$WORKDIR/repo:$WORKDIR/antidoom/src:$WORKDIR/IFBench"
export HF_HOME="$WORKDIR/hf_cache"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export PYTORCH_ROCM_ARCH=gfx942
export GPU_ARCHS=gfx942
export AITER_USE_SYSTEM_TRITON=1
export AITER_JIT_DIR="$WORKDIR/runtime/cache/aiter"
export TRITON_CACHE_DIR="$WORKDIR/runtime/cache/triton"
export AWS_DEFAULT_REGION=us-east-1

python -m pip install -q boto3 kubernetes
python - <<'PY'
import time
from kubernetes import client, config
config.load_incluster_config()
batch = client.BatchV1Api()
while True:
    try:
        job = batch.read_namespaced_job("__BENCH_JOB__", "sias")
    except Exception as error:
        if getattr(error, "status", None) == 404:
            time.sleep(60)
            continue
        raise
    conds = {c.type: c.status for c in (job.status.conditions or [])}
    if conds.get("Complete") == "True" or conds.get("Failed") == "True":
        print("benchmark finished:", conds, flush=True)
        break
    time.sleep(60)
PY

python - <<'PY'
import os, boto3
prefix = os.environ["S3_PREFIX"].removeprefix("s3://")
bucket, _, key = prefix.partition("/")
boto3.client("s3").download_file(bucket, key + "/code.tar.gz",
                                 os.environ["WORKDIR"] + "/bench-code.tar.gz")
PY
tar -xzf "$WORKDIR/bench-code.tar.gz" -C "$WORKDIR/repo"

python - <<'PY'
import boto3, os
try:
    token = boto3.client("s3").get_object(
        Bucket="sias-indic-pipeline", Key="scratch/eval-hf-token")["Body"].read().decode().strip()
    with open(os.environ["WORKDIR"] + "/hf_token", "w") as handle:
        handle.write(token)
except Exception:
    pass
PY
if [ -s "$WORKDIR/hf_token" ]; then export HF_TOKEN="$(cat "$WORKDIR/hf_token")"; fi

python -m spark_cpt.external_bench \
  --root "$BENCH_ROOT/external" \
  --workdir "$WORKDIR" \
  --ifbench-root "$WORKDIR/IFBench" \
  --cache-dir "$BENCH_ROOT/cache" \
  --gpu-mem 0.92 --seqs 512

python - <<'PY' || echo "[warn] S3 upload failed"
import os, boto3
from pathlib import Path
prefix = os.environ["S3_PREFIX"].removeprefix("s3://")
bucket, _, key = prefix.partition("/")
s3 = boto3.client("s3")
root = Path(os.environ["BENCH_ROOT"]) / "external"
for path in root.rglob("*"):
    if path.is_file():
        s3.upload_file(str(path), bucket, key + "/external/" + str(path.relative_to(root)))
PY
echo "external benchmark complete"
'''


def job_manifest(name=NAME, *, bench_job=BENCH_JOB, bench_root=BENCH_ROOT,
                 antidoom_workdir=ANTIDOOM_WORKDIR, s3_prefix=S3_PREFIX,
                 suspend=True):
    run = (RUN.replace("__BENCH_JOB__", bench_job)
              .replace("$ANTIDOOM_WORKDIR", antidoom_workdir)
              .replace("$BENCH_ROOT", bench_root)
              .replace("$S3_PREFIX", s3_prefix))
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {"name": name, "namespace": "sias",
                     "labels": {"app": "terminus-external-bench", "hardware": "mi300x"}},
        "spec": {
            "backoffLimit": 0,
            "completions": 1,
            "parallelism": 1,
            "suspend": suspend,
            "activeDeadlineSeconds": 172800,
            "template": {
                "metadata": {"labels": {"app": "terminus-external-bench"}},
                "spec": {
                    "restartPolicy": "Never",
                    "nodeSelector": {"kubernetes.io/hostname": "kube-gpu"},
                    "containers": [{
                        "name": "external",
                        "image": "vllm/vllm-openai-rocm:v0.32.0",
                        "imagePullPolicy": "IfNotPresent",
                        "command": ["bash", "-c", run],
                        "env": [
                            {"name": "AWS_ACCESS_KEY_ID", "valueFrom": {"secretKeyRef": {"name": "translation-aws", "key": "access_key_id"}}},
                            {"name": "AWS_SECRET_ACCESS_KEY", "valueFrom": {"secretKeyRef": {"name": "translation-aws", "key": "secret_access_key"}}},
                            {"name": "AWS_DEFAULT_REGION", "value": "us-east-1"},
                        ],
                        "resources": {
                            "requests": {"cpu": "8", "memory": "192Gi", "amd.com/gpu": "2"},
                            "limits": {"cpu": "8", "memory": "192Gi", "amd.com/gpu": "2"},
                        },
                        "volumeMounts": [
                            {"name": "data", "mountPath": "/data"},
                            {"name": "shm", "mountPath": "/dev/shm"},
                        ],
                    }],
                    "volumes": [
                        {"name": "data", "hostPath": {"path": "/var/lib/sias-ci1", "type": "Directory"}},
                        {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}},
                    ],
                },
            },
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--suspend", action="store_true", default=True)
    args = parser.parse_args(argv)
    manifest = job_manifest(suspend=args.suspend)
    Path(args.output).write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": args.output, "name": NAME}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
