"""Render the Terminus benchmark job that runs after the AntiDoom v3 job.

The job is created suspended. A local watcher unsuspends it when AntiDoom
completes or fails. The main container uses the AntiDoom-selected checkpoint
when it exists, otherwise the previous successful release checkpoint. It runs
the English + Indic matrix on the same 2x MI300X node and never trains.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

IMAGE = "vllm/vllm-openai-rocm:v0.32.0"
NAME = "terminus-bench-20261209"
ANTIDOOM_WORKDIR = "/data/antidoom_v3_20261208"
BENCH_ROOT = "/data/terminus_bench_20261209"
S3_PREFIX = "s3://ci-sias-indic-pipeline/scratch/terminus-bench-20261209"
SUITES = ",".join((
    "math500", "gsm8k", "ifeval",
    "mmlu", "mmlu_pro",
    # Run the three Indic code/IF suites first among the remaining high-mode work.
    "indic_ifeval", "indic_humaneval", "indic_mbpp",
    "milu_1_5", "bhashabench", "indic_mmlu_pro",
    "indic_arc_challenge", "indic_jee_bench", "indic_gsm8k", "indic_math_500",
    # Run the newly added IndicGenBench suites before IFBench.
    "xorqa_in", "crosssum_in", "belebele",
    "ifbench", "gpqa", "aime2026", "indic_aime_2026", "indic_frontier_math", "wmt24pp",
))
# Hard suites are scored thinking-high only; non-thinking is not informative
# for them and would roughly double the wall time.
THINKING_ONLY = {
    "mmlu_pro", "gpqa", "aime2026",
    "indic_jee_bench", "indic_math_500",
    "indic_aime_2026", "indic_frontier_math",
}
SUITES_HIGH = SUITES
SUITES_OFF = ",".join(s for s in SUITES.split(",") if s not in THINKING_ONLY)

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
export INDIC_LIMIT="${INDIC_LIMIT:-0}"
export ANTIDOOM_VLLM_EAGER=0
export ANTIDOOM_VLLM_ATTN_BACKEND=TRITON_ATTN

# Refresh the host repo with the current benchmark code.
python -m pip install -q boto3 math-verify lm_eval==0.4.13 langdetect immutabledict emoji
python -m pip install -q --no-deps --no-build-isolation -e "$WORKDIR/Spark-plugin"
python - <<'PY'
import os, boto3
prefix = os.environ["S3_PREFIX"].removeprefix("s3://")
bucket, _, key = prefix.partition("/")
boto3.client("s3").download_file(bucket, key + "/code.tar.gz",
                                 os.environ["WORKDIR"] + "/bench-code.tar.gz")
PY
tar -xzf "$WORKDIR/bench-code.tar.gz" -C "$WORKDIR/repo"

# Gated Indic datasets need the evaluation HF token.
python - <<'PY'
import boto3, os
try:
    token = boto3.client("s3").get_object(
        Bucket="ci-sias-indic-pipeline", Key="scratch/eval-hf-token")["Body"].read().decode().strip()
    with open(os.environ["WORKDIR"] + "/hf_token", "w") as handle:
        handle.write(token)
except Exception:
    pass
PY
if [ -s "$WORKDIR/hf_token" ]; then export HF_TOKEN="$(cat "$WORKDIR/hf_token")"; fi

MODEL="${BENCH_MODEL:-}"
if [ -z "$MODEL" ]; then
  if [ -f "$WORKDIR/SELECTED.json" ]; then
    MODEL=$(python -c "import json; print(json.load(open('$WORKDIR/SELECTED.json'))['selected']['model'])" 2>/dev/null || true)
  fi
fi
if [ -z "$MODEL" ] || [ ! -d "$MODEL" ]; then
  MODEL="$WORKDIR/base_model"
  echo "falling back to the previous successful checkpoint: $MODEL"
fi
export MODEL
echo "benchmark model: $MODEL"
mkdir -p "$BENCH_ROOT/high" "$BENCH_ROOT/off" "$BENCH_ROOT/cache"
# Reuse the AntiDoom confirmation results only when scoring the same model.
if [ -z "${BENCH_MODEL:-}" ] && [ -d "$WORKDIR/confirm_results" ]; then
  cp -n "$WORKDIR/confirm_results"/*.json "$BENCH_ROOT/high/" 2>/dev/null || true
  echo "reused AntiDoom confirmation results for the high mode"
fi

# Keep completed shard results and the warm cache so a restart resumes instead
# of re-running finished suites. Clear them manually for a clean rerun.
python -m spark_cpt.antidoom_v3_confirm warm \
  --suites "__SUITES_HIGH__" --cache-dir "$BENCH_ROOT/cache" \
  --workdir "$WORKDIR" --ifbench-root "$WORKDIR/IFBench" \
  || echo "[warn] warm failed; continuing"

for mode in high off; do
  if [ "$mode" = "high" ]; then SUITES="__SUITES_HIGH__"; else SUITES="__SUITES_OFF__"; fi
  for shard in 0 1; do
    HIP_VISIBLE_DEVICES="$shard" CUDA_VISIBLE_DEVICES="$shard" \
      python -m spark_cpt.antidoom_v3_confirm run \
      --model "$MODEL" --out-dir "$BENCH_ROOT/$mode" --suites "$SUITES" \
      --cache-dir "$BENCH_ROOT/cache" --workdir "$WORKDIR" \
      --ifbench-root "$WORKDIR/IFBench" --shard "$shard" --shards 2 \
      --thinking "$mode" --gpu-mem 0.92 --seqs 512 &
  done
  wait || echo "[warn] a shard failed; continuing"
  python -m spark_cpt.antidoom_v3_confirm merge \
    --out-dir "$BENCH_ROOT/$mode" --summary-out "$BENCH_ROOT/$mode/SUMMARY.json" \
    --suites "$SUITES" --shards 2 --thinking "$mode" \
    || echo "[warn] merge failed; continuing"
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

python - <<'PY' || echo "[warn] S3 upload failed"
import os, boto3
from pathlib import Path
prefix = os.environ["S3_PREFIX"].removeprefix("s3://")
bucket, _, key = prefix.partition("/")
s3 = boto3.client("s3")
root = Path(os.environ["BENCH_ROOT"])
for path in root.rglob("*"):
    if path.is_file() and "cache" not in path.parts:
        s3.upload_file(str(path), bucket, key + "/results/" + str(path.relative_to(root)))
PY
echo "benchmark complete"
'''


def job_manifest(name=NAME, *, suites=SUITES, suites_off=SUITES_OFF,
                 bench_root=BENCH_ROOT, antidoom_workdir=ANTIDOOM_WORKDIR,
                 s3_prefix=S3_PREFIX, indic_limit=0,
                 model=ANTIDOOM_WORKDIR + "/base_model"):
    run = (RUN.replace("__SUITES_HIGH__", suites)
              .replace("__SUITES_OFF__", suites_off)
              .replace("$BENCH_ROOT", bench_root)
              .replace("$ANTIDOOM_WORKDIR", antidoom_workdir)
              .replace("$S3_PREFIX", s3_prefix))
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
                      containers=[dict(
                        name="bench", image=IMAGE, imagePullPolicy="IfNotPresent",
                        command=["bash", "-eu", "-o", "pipefail", "-c", run],
                        env=[
                          dict(name="ANTIDOOM_WORKDIR", value=antidoom_workdir),
                          dict(name="BENCH_ROOT", value=bench_root),
                          dict(name="SUITES", value=suites),
                          dict(name="S3_PREFIX", value=s3_prefix),
                          dict(name="INDIC_LIMIT", value=str(indic_limit)),
                          dict(name="BENCH_MODEL", value=model),
                          dict(name="AWS_ACCESS_KEY_ID", valueFrom=dict(secretKeyRef=dict(
                            name="translation-aws", key="access_key_id"))),
                          dict(name="AWS_SECRET_ACCESS_KEY", valueFrom=dict(secretKeyRef=dict(
                            name="translation-aws", key="secret_access_key"))),
                        ],
                        resources=dict(
                          requests={"amd.com/gpu": "2", "cpu": "8", "memory": "128Gi"},
                          limits={"amd.com/gpu": "2", "cpu": "8", "memory": "192Gi"}),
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
    parser.add_argument("--suites-off", default=SUITES_OFF)
    parser.add_argument("--bench-root", default=BENCH_ROOT)
    parser.add_argument("--antidoom-workdir", default=ANTIDOOM_WORKDIR)
    parser.add_argument("--s3-prefix", default=S3_PREFIX)
    parser.add_argument("--indic-limit", type=int, default=0)
    parser.add_argument("--model", default=ANTIDOOM_WORKDIR + "/base_model")
    args = parser.parse_args(argv)
    manifest = job_manifest(args.name, suites=args.suites,
                            suites_off=args.suites_off,
                            bench_root=args.bench_root,
                            antidoom_workdir=args.antidoom_workdir,
                            s3_prefix=args.s3_prefix,
                            indic_limit=args.indic_limit,
                            model=args.model)
    Path(args.output).write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(manifest=str(args.output), name=args.name,
                          suites_high=len(args.suites.split(",")),
                          suites_off=len(args.suites_off.split(",")))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
