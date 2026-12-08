"""Render the Terminus benchmark job that runs after the AntiDoom v3 job.

The job waits for the AntiDoom confirmation summary on the shared host path,
then runs the full English + Indic matrix in thinking-high and non-thinking
modes on the same 2x MI300X node. It never provisions hardware and never
trains. Apply the manifest with kubectl; this module only writes files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGE = "vllm/vllm-openai-rocm:v0.32.0"
NAME = "terminus-bench-20261209"
ANTIDOOM_WORKDIR = "/data/antidoom_v3_20261208"
BENCH_ROOT = "/data/terminus_bench_20261209"
S3_PREFIX = "s3://sias-indic-pipeline/scratch/terminus-bench-20261209"
SUITES = ",".join((
    "math500", "gsm8k", "ifeval", "ifbench", "gpqa", "aime2026",
    "milu_1_5", "bhashabench", "indic_mmlu_pro", "indic_arc_challenge",
    "indic_gpqa", "indic_jee_bench", "indic_gsm8k", "indic_math_500",
    "indic_aime_2026", "indic_frontier_math", "indic_ifeval",
    "indic_humaneval", "indic_mbpp", "wmt24pp", "in22_gen", "in22_conv",
))

WAIT = r'''
set -eu
for i in $(seq 1 720); do
  if [ -f "$ANTIDOOM_WORKDIR/CONFIRM_SUMMARY.json" ]; then
    echo "antidoom confirmation present"
    exit 0
  fi
  sleep 60
done
echo "timed out waiting for antidoom confirmation" >&2
exit 1
'''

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
export MAX_JOBS=8
export AITER_MAX_JOBS=8
export AITER_JIT_DIR="$WORKDIR/runtime/cache/aiter"
export TRITON_CACHE_DIR="$WORKDIR/runtime/cache/triton"
export AWS_DEFAULT_REGION=us-east-1

MODEL=$(python -c "import json; print(json.load(open('$WORKDIR/SELECTED.json'))['selected']['model'])")
echo "benchmark model: $MODEL"
mkdir -p "$BENCH_ROOT/high" "$BENCH_ROOT/off" "$BENCH_ROOT/cache"

python -m spark_cpt.antidoom_v3_confirm warm \
  --suites "$SUITES" --cache-dir "$BENCH_ROOT/cache" \
  --workdir "$WORKDIR" --ifbench-root "$WORKDIR/IFBench"

for mode in high off; do
  for shard in 0 1; do
    python -m spark_cpt.antidoom_v3_confirm run \
      --model "$MODEL" --out-dir "$BENCH_ROOT/$mode" --suites "$SUITES" \
      --cache-dir "$BENCH_ROOT/cache" --workdir "$WORKDIR" \
      --ifbench-root "$WORKDIR/IFBench" --shard "$shard" --shards 2 \
      --thinking "$mode" &
  done
  wait
  python -m spark_cpt.antidoom_v3_confirm merge \
    --out-dir "$BENCH_ROOT/$mode" --summary-out "$BENCH_ROOT/$mode/SUMMARY.json" \
    --suites "$SUITES" --shards 2 --thinking "$mode"
done

# Phase 2: English code and tool use through chat_eval's vLLM path.
export EVAL_VLLM_LEN=16384 EVAL_VLLM_WAVE=64 EVAL_CONTEXT=16384
python -m spark_cpt.chat_eval --model "$MODEL" --name terminus \
  --tasks humaneval,mbpp,bfcl_simple --engine vllm \
  --out "$BENCH_ROOT/chat" || true

python - <<'PY'
import json, os
from pathlib import Path
root = Path(os.environ["BENCH_ROOT"])
master = {"model": os.environ.get("MODEL", ""), "modes": {}}
for mode in ("high", "off"):
    path = root / mode / "SUMMARY.json"
    if path.exists():
        master["modes"][mode] = json.loads(path.read_text())
(root / "SUMMARY.json").write_text(json.dumps(master, indent=2))
PY

aws s3 cp --recursive "$BENCH_ROOT" "$S3_PREFIX/results/" || true
echo "benchmark complete"
'''


def job_manifest(name=NAME, *, suites=SUITES, bench_root=BENCH_ROOT,
                 antidoom_workdir=ANTIDOOM_WORKDIR, s3_prefix=S3_PREFIX):
    run = (RUN.replace("$SUITES", suites)
              .replace("$BENCH_ROOT", bench_root)
              .replace("$ANTIDOOM_WORKDIR", antidoom_workdir)
              .replace("$S3_PREFIX", s3_prefix))
    wait = WAIT.replace("$ANTIDOOM_WORKDIR", antidoom_workdir)
    return dict(
        apiVersion="batch/v1", kind="Job",
        metadata=dict(name=name, namespace="sias",
                      labels=dict(app="terminus-bench", hardware="mi300x")),
        spec=dict(backoffLimit=0, completions=1, parallelism=1, suspend=True,
                  ttlSecondsAfterFinished=604800, activeDeadlineSeconds=172800,
                  template=dict(metadata=dict(labels=dict(app="terminus-bench")),
                    spec=dict(restartPolicy="Never", automountServiceAccountToken=False,
                      nodeSelector={"kubernetes.io/hostname": "kube-gpu"},
                      terminationGracePeriodSeconds=900,
                      initContainers=[dict(
                        name="wait-antidoom", image=IMAGE,
                        command=["sh", "-c", wait],
                        env=[dict(name="ANTIDOOM_WORKDIR", value=antidoom_workdir)],
                        volumeMounts=[dict(name="data", mountPath="/data")])],
                      containers=[dict(
                        name="bench", image=IMAGE, imagePullPolicy="IfNotPresent",
                        command=["bash", "-eu", "-o", "pipefail", "-c", run],
                        env=[
                          dict(name="ANTIDOOM_WORKDIR", value=antidoom_workdir),
                          dict(name="BENCH_ROOT", value=bench_root),
                          dict(name="SUITES", value=suites),
                          dict(name="S3_PREFIX", value=s3_prefix),
                          dict(name="AWS_ACCESS_KEY_ID", valueFrom=dict(secretKeyRef=dict(
                            name="translation-aws", key="access_key_id"))),
                          dict(name="AWS_SECRET_ACCESS_KEY", valueFrom=dict(secretKeyRef=dict(
                            name="translation-aws", key="secret_access_key"))),
                        ],
                        resources=dict(
                          requests={"amd.com/gpu": "2", "cpu": "8", "memory": "128Gi"},
                          limits={"amd.com/gpu": "2", "cpu": "16", "memory": "192Gi"}),
                        volumeMounts=[dict(name="data", mountPath="/data"),
                                      dict(name="shm", mountPath="/dev/shm")],
                        securityContext=dict(allowPrivilegeEscalation=False,
                                             capabilities=dict(add=["IPC_LOCK"])))],
                      volumes=[dict(name="data", hostPath=dict(
                                    path="/var/lib/sias-ci1", type="Directory")),
                               dict(name="shm", emptyDir=dict(
                                    medium="Memory", sizeLimit="8Gi"))]))))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", default=NAME)
    parser.add_argument("--suites", default=SUITES)
    parser.add_argument("--bench-root", default=BENCH_ROOT)
    parser.add_argument("--antidoom-workdir", default=ANTIDOOM_WORKDIR)
    parser.add_argument("--s3-prefix", default=S3_PREFIX)
    args = parser.parse_args(argv)
    manifest = job_manifest(args.name, suites=args.suites,
                            bench_root=args.bench_root,
                            antidoom_workdir=args.antidoom_workdir,
                            s3_prefix=args.s3_prefix)
    Path(args.output).write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(manifest=str(args.output), name=args.name,
                          suites=len(args.suites.split(",")))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
