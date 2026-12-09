#!/usr/bin/env bash
set -uo pipefail

# End-to-end 7-day Spark 2026 Post-Training Pipeline on 2x AMD MI300X:
#   Stage 0: Day-0 Setup + Sandbox Stress Test + Data Prep (S3 + 2026 HF + Agentic Worlds)
#            (Zero redundant SFT — starts directly from AntiDoom/Post-OPD checkpoint)
#   Stage 1: Sequential 7-Specialist RL Runs (JustRL + GSPO + RLSD / decoupled SDPO + Agentic ReTerm/GiGPO)
#   Stage 2: VRAM-Resident Multi-Domain On-Policy Distillation (MOPD + TrOPD, OPRD off)
#   Stage 3: Frozen Held-Out Gate + Final HF Model Export

WORKDIR="${WORKDIR:-/data/spark_rl_2026}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-$WORKDIR/venv/bin/python}"
BUCKET="${BUCKET:-nemotron-training-data-us-east-1}"
RELEASE_PREFIX="${RELEASE_PREFIX:-spark-cpt/antidoom-opd-20261206/release-format-20261206/model/}"
ANTIDOOM_WORKDIR="${ANTIDOOM_WORKDIR:-/data/antidoom_v3_20261208}"
USE_ANTIDOOM_SELECTED="${USE_ANTIDOOM_SELECTED:-1}"
INCLUDE_HF="${INCLUDE_HF:-1}"
SPECIALISTS="${SPECIALISTS:-math science code tool_calling agentic_harness long_context indic_if}"
PACK_LENGTH="${PACK_LENGTH:-16384}"
EVAL_EVERY="${EVAL_EVERY:-20}"
KEEP_LAST="${KEEP_LAST:-3}"
PRECISION="${PRECISION:-fp8}"
OPRD_WEIGHT="${OPRD_WEIGHT:-0.0}"
MOPD_HOURS="${MOPD_HOURS:-36.0}"
MOPD_STEPS="${MOPD_STEPS:-400}"

export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS=1
export PYTORCH_ROCM_ARCH="${PYTORCH_ROCM_ARCH:-gfx942}"
export GPU_ARCHS="${GPU_ARCHS:-gfx942}"
export AITER_USE_SYSTEM_TRITON="${AITER_USE_SYSTEM_TRITON:-1}"
export AITER_JIT_DIR="${AITER_JIT_DIR:-$WORKDIR/cache/aiter}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$WORKDIR/cache/triton}"

mkdir -p "$WORKDIR/logs" "$WORKDIR/init" "$WORKDIR/data" "$WORKDIR/specialists" "$WORKDIR/mopd" "$WORKDIR/final_hf_model" "$AITER_JIT_DIR" "$TRITON_CACHE_DIR"

if [[ ! -x "$PY" ]]; then
  if ! WORKDIR="$WORKDIR" REPO_DIR="$REPO_DIR" bash "$REPO_DIR/spark_rl/setup_mi300x.sh"; then
    echo "[fatal] environment setup failed" >&2
    exit 1
  fi
fi
# IFEval scoring deps for the baseline/final gates.
"$PY" -m pip install -q langdetect lm_eval==0.4.13 immutabledict 2>/dev/null || true

echo "[0/4] Resolving starting checkpoint (skipping redundant SFT)"
if [[ ! -s "$WORKDIR/init/model.safetensors" ]]; then
  SRC_DIR=""
  if [[ "$USE_ANTIDOOM_SELECTED" == "1" && -s "$ANTIDOOM_WORKDIR/SELECTED.json" ]]; then
    SRC_DIR="$("$PY" -c "
import json, os
d = json.load(open('$ANTIDOOM_WORKDIR/SELECTED.json'))
sel = d.get('selected') or {}
cand = d.get('selected_model') or sel.get('model') or ''
passed = bool(sel.get('passed_gate', True))
if cand and (passed or os.environ.get('ALLOW_UNPASSED_ANTIDOOM', '1') == '1') and os.path.isfile(cand + '/model.safetensors'):
    print(cand)
")"
    if [[ -n "$SRC_DIR" ]]; then
      echo "[0/4] Starting from AntiDoom v3 selected checkpoint: $SRC_DIR"
    fi
  fi
  if [[ -z "$SRC_DIR" && -s "$ANTIDOOM_WORKDIR/base_model/model.safetensors" ]]; then
    SRC_DIR="$ANTIDOOM_WORKDIR/base_model"
    echo "[0/4] Starting from cached release checkpoint: $SRC_DIR"
  fi
  if [[ -n "$SRC_DIR" && -s "$SRC_DIR/model.safetensors" ]]; then
    cp -f "$SRC_DIR"/* "$WORKDIR/init/"
    for extra in chat_template.jinja configuration_spark.py modeling_spark.py tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json config.json; do
      if [[ ! -f "$WORKDIR/init/$extra" && -f "$ANTIDOOM_WORKDIR/base_model/$extra" ]]; then
        cp -f "$ANTIDOOM_WORKDIR/base_model/$extra" "$WORKDIR/init/$extra"
      fi
    done
  else
    "$PY" - << 'PYEOF'
import boto3, os
from pathlib import Path
s3 = boto3.client("s3")
bucket = os.environ["BUCKET"]
prefix = os.environ["RELEASE_PREFIX"]
dst = Path(os.environ["WORKDIR"]) / "init"
dst.mkdir(parents=True, exist_ok=True)
for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
    for obj in page.get("Contents", []):
        rel = obj["Key"][len(prefix):]
        if rel:
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(bucket, obj["Key"], str(dst / rel))
PYEOF
  fi
fi

echo "[0/4] Running Day-0 Sandbox Stress-Test"
"$PY" -m spark_rl.cli smoke-sandbox || echo "[warn] sandbox smoke failed; continuing"

echo "[1/4] Preparing decontaminated 7-specialist datasets"
PREP_ARGS=(--output "$WORKDIR/data" --bucket "$BUCKET" --customer-worlds 200)
if [[ -s "$ANTIDOOM_WORKDIR/tasks_20k.jsonl" ]]; then
  PREP_ARGS+=(--tasks-jsonl "$ANTIDOOM_WORKDIR/tasks_20k.jsonl")
fi
if [[ -s "$ANTIDOOM_WORKDIR/excluded_fingerprints.json" ]]; then
  PREP_ARGS+=(--exclude "$ANTIDOOM_WORKDIR/excluded_fingerprints.json")
fi
if [[ "$INCLUDE_HF" == "1" ]]; then
  PREP_ARGS+=(--include-hf)
fi
if [[ ! -s "$WORKDIR/data/MANIFEST.json" ]]; then
  timeout 3600 "$PY" -m spark_rl.cli prepare-data "${PREP_ARGS[@]}" || echo "[warn] full data prep failed/timed out; continuing"
fi
if [[ ! -s "$WORKDIR/data/MANIFEST.json" ]]; then
  echo "[warn] falling back to S3+local dataset (no HF)"
  rm -rf "$WORKDIR/data"
  S3_ARGS=(--output "$WORKDIR/data" --bucket "$BUCKET" --customer-worlds 200)
  if [[ -s "$ANTIDOOM_WORKDIR/tasks_20k.jsonl" ]]; then
    S3_ARGS+=(--tasks-jsonl "$ANTIDOOM_WORKDIR/tasks_20k.jsonl")
  fi
  if [[ -s "$ANTIDOOM_WORKDIR/excluded_fingerprints.json" ]]; then
    S3_ARGS+=(--exclude "$ANTIDOOM_WORKDIR/excluded_fingerprints.json")
  fi
  timeout 1800 "$PY" -m spark_rl.cli prepare-data "${S3_ARGS[@]}" || echo "[warn] S3 data prep failed; continuing"
fi
if [[ ! -s "$WORKDIR/data/MANIFEST.json" ]]; then
  echo "[warn] last-resort local-only dataset"
  rm -rf "$WORKDIR/data"
  LOCAL_ARGS=(--output "$WORKDIR/data" --bucket "$BUCKET" --customer-worlds 200 --no-s3)
  if [[ -s "$ANTIDOOM_WORKDIR/tasks_20k.jsonl" ]]; then
    LOCAL_ARGS+=(--tasks-jsonl "$ANTIDOOM_WORKDIR/tasks_20k.jsonl")
  fi
  if [[ -s "$ANTIDOOM_WORKDIR/excluded_fingerprints.json" ]]; then
    LOCAL_ARGS+=(--exclude "$ANTIDOOM_WORKDIR/excluded_fingerprints.json")
  fi
  "$PY" -m spark_rl.cli prepare-data "${LOCAL_ARGS[@]}" || echo "[warn] local data prep failed; continuing"
fi

echo "[1/4] Recording baseline held-out metrics"
"$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m spark_rl.cli eval-gate \
  --init "$WORKDIR/init" \
  --data-root "$WORKDIR/data" \
  --precision bf16 \
  --output "$WORKDIR/baseline_report.json" \
  || echo "[warn] baseline gate failed; continuing"

echo "[2/4] Training Specialists ($SPECIALISTS)"
TEACHER_ARGS=()
for dom in $SPECIALISTS; do
  if [[ ! -s "$WORKDIR/data/$dom/train.jsonl" ]]; then
    echo "[2/4] Skipping $dom (no train rows)"
    continue
  fi
  OUT_DOM="$WORKDIR/specialists/$dom"
  echo "[2/4] Training specialist: $dom"
  if ! "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m spark_rl.cli train-specialist \
    --domain "$dom" \
    --init "$WORKDIR/init" \
    --train "$WORKDIR/data/$dom/train.jsonl" \
    --heldout "$WORKDIR/data/$dom/heldout.jsonl" \
    --output "$OUT_DOM" \
    --pack-length "$PACK_LENGTH" \
    --eval-every "$EVAL_EVERY" \
    --keep-last "$KEEP_LAST" \
    --precision "$PRECISION" \
    --resume; then
    echo "[warn] specialist $dom failed; continuing"
    continue
  fi
  if [[ -s "$OUT_DOM/ckpt-best.pt" ]]; then
    TEACHER_ARGS+=("$dom=$OUT_DOM/ckpt-best.pt")
  fi
done

if [[ ${#TEACHER_ARGS[@]} -gt 0 ]]; then
  echo "[3/4] Running VRAM-Resident MOPD+TrOPD Consolidation (${#TEACHER_ARGS[@]} specialists)"
  "$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
    -m spark_rl.cli consolidate-mopd \
    --init "$WORKDIR/init" \
    --teachers "${TEACHER_ARGS[@]}" \
    --data-root "$WORKDIR/data" \
    --output "$WORKDIR/mopd" \
    --export-dir "$WORKDIR/final_hf_model" \
    --hours "$MOPD_HOURS" \
    --max-steps "$MOPD_STEPS" \
    --pack-length "$PACK_LENGTH" \
    --oprd-weight "$OPRD_WEIGHT" \
    --eval-every "$EVAL_EVERY" \
    --precision "$PRECISION" \
    || echo "[warn] MOPD failed; continuing"
fi

echo "[4/4] Final Frozen Eval Gate vs Baseline"
"$PY" -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m spark_rl.cli eval-gate \
  --init "$WORKDIR/final_hf_model" \
  --data-root "$WORKDIR/data" \
  --baseline-report "$WORKDIR/baseline_report.json" \
  --precision bf16 \
  --output "$WORKDIR/FINAL_GATE_REPORT.json" \
  || echo "[warn] final gate failed"

echo "[done] Outputs in $WORKDIR/final_hf_model and $WORKDIR/FINAL_GATE_REPORT.json"
