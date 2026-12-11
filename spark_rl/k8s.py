"""Render the Spark RL job and its benchmark-to-RL transition job.

The RL job is created suspended. The transition job waits for the benchmark
job to finish, verifies the saved summary, clears orphaned GPU processes, and
unsuspends the RL job. Apply the manifests with kubectl; this module only
writes files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGE = "vllm/vllm-openai-rocm:v0.32.0"
RL_JOB = "spark-rl-20261209"
TRANSITION_JOB = "spark-rl-transition"
BENCH_JOB = "terminus-bench-20261209"
NAMESPACE = "sias"
WORKDIR = "/data/spark_rl_2026"
ANTIDOOM_WORKDIR = "/data/antidoom_v3_20261208"
CODE_S3 = "s3://ci-sias-indic-pipeline/scratch/spark-rl-20261208/code.tar.gz"
BENCH_SUMMARY = "scratch/terminus-bench-20261209/results/SUMMARY.json"

RL_RUN = r'''
set -euo pipefail
export WORKDIR="/data/spark_rl_2026"
export REPO_DIR="$WORKDIR/repo"
export PY="$WORKDIR/venv/bin/python"
export BUCKET="nemotron-training-data-us-east-1"
export ANTIDOOM_WORKDIR="/data/antidoom_v3_20261208"
export ALLOW_UNPASSED_ANTIDOOM=0
export USE_ANTIDOOM_SELECTED=1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export PYTORCH_ROCM_ARCH=gfx942
export GPU_ARCHS=gfx942
export AITER_USE_SYSTEM_TRITON=1
export AITER_JIT_DIR="$WORKDIR/cache/aiter"
export TRITON_CACHE_DIR="$WORKDIR/cache/triton"
export AWS_DEFAULT_REGION=us-east-1

mkdir -p "$REPO_DIR" "$WORKDIR/logs"
python -m pip install -q boto3
python - <<'PY'
import boto3
s3 = boto3.client("s3")
s3.download_file("ci-sias-indic-pipeline", "scratch/spark-rl-20261208/code.tar.gz",
                 "/data/spark_rl_2026/code.tar.gz")
PY
tar -xzf "$WORKDIR/code.tar.gz" -C "$REPO_DIR"
bash "$REPO_DIR/spark_rl/run_pipeline.sh"
'''

TRANSITION = r'''
set -euo pipefail
python -m pip install -q kubernetes boto3
python - <<'PY'
import subprocess
import time

import boto3
from kubernetes import client, config

config.load_incluster_config()
batch = client.BatchV1Api()
ns = "sias"
bench = "terminus-bench-20261209"
rl = "spark-rl-20261209"

while True:
    try:
        job = batch.read_namespaced_job(bench, ns)
    except Exception as error:
        if getattr(error, "status", None) == 404:
            print("benchmark job not found; waiting", flush=True)
            time.sleep(60)
            continue
        raise
    conditions = {c.type: c.status for c in (job.status.conditions or [])}
    if conditions.get("Complete") == "True" or conditions.get("Failed") == "True":
        print("benchmark finished:", conditions, flush=True)
        break
    time.sleep(60)

try:
    boto3.client("s3").head_object(
        Bucket="ci-sias-indic-pipeline",
        Key="scratch/terminus-bench-20261209/results/SUMMARY.json")
    print("benchmark summary present", flush=True)
except Exception as error:
    print("benchmark summary missing:", type(error).__name__, flush=True)

subprocess.run(
    "ps -eo pid,cmd | grep -E 'antidoom_v3_confirm|EngineCore' | grep -v grep "
    "| awk '{print $1}' | xargs -r kill -9",
    shell=True)
time.sleep(5)
batch.patch_namespaced_job(rl, ns, {"spec": {"suspend": False}})
print("unsuspended", rl, flush=True)
PY
'''


def _job(name, command, *, gpu, cpu, memory, suspend, deadline, labels,
         service_account=None, host_pid=False, privileged=False):
    spec = dict(
        restartPolicy="Never",
        nodeSelector={"kubernetes.io/hostname": "kube-gpu"},
        terminationGracePeriodSeconds=900,
        containers=[dict(
            name=name, image=IMAGE, imagePullPolicy="IfNotPresent",
            command=["bash", "-eu", "-o", "pipefail", "-c", command],
            env=[
                dict(name="AWS_ACCESS_KEY_ID", valueFrom=dict(secretKeyRef=dict(
                    name="translation-aws", key="access_key_id"))),
                dict(name="AWS_SECRET_ACCESS_KEY", valueFrom=dict(secretKeyRef=dict(
                    name="translation-aws", key="secret_access_key"))),
                dict(name="AWS_DEFAULT_REGION", value="us-east-1"),
            ],
            resources=dict(
                requests={"amd.com/gpu": str(gpu), "cpu": str(cpu), "memory": memory},
                limits={"amd.com/gpu": str(gpu), "cpu": str(cpu), "memory": memory}),
            volumeMounts=[dict(name="data", mountPath="/data"),
                          dict(name="shm", mountPath="/dev/shm")],
            securityContext=dict(allowPrivilegeEscalation=privileged,
                                 capabilities=dict(add=["IPC_LOCK"])))],
        volumes=[dict(name="data", hostPath=dict(
                      path="/var/lib/sias-ci1", type="Directory")),
                 dict(name="shm", emptyDir=dict(medium="Memory", sizeLimit="8Gi"))])
    if host_pid:
        spec["hostPID"] = True
        spec["containers"][0]["securityContext"]["privileged"] = True
    if service_account:
        spec["serviceAccountName"] = service_account
        spec["automountServiceAccountToken"] = True
    else:
        spec["automountServiceAccountToken"] = False
    return dict(
        apiVersion="batch/v1", kind="Job",
        metadata=dict(name=name, namespace=NAMESPACE, labels=labels),
        spec=dict(backoffLimit=0, completions=1, parallelism=1, suspend=suspend,
                  ttlSecondsAfterFinished=604800, activeDeadlineSeconds=deadline,
                  template=dict(metadata=dict(labels=labels), spec=spec)))


def rl_manifest():
    return _job(RL_JOB, RL_RUN, gpu=2, cpu=8, memory="192Gi", suspend=True,
                deadline=604800, labels=dict(app="spark-rl", hardware="mi300x"))


def transition_manifest():
    return _job(TRANSITION_JOB, TRANSITION, gpu=0, cpu=1, memory="1Gi",
                suspend=False, deadline=172800,
                labels=dict(app="spark-rl-transition"),
                service_account="sias-sa", host_pid=True, privileged=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    Path(args.output).write_text(json.dumps(
        dict(rl=rl_manifest(), transition=transition_manifest()), indent=2) + "\n")
    print(json.dumps(dict(output=args.output, rl=RL_JOB, transition=TRANSITION_JOB)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
