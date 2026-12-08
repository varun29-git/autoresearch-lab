#!/usr/bin/env bash
set -euo pipefail

# Terminus 1.1 end-to-end preparation and bounded pilot on 2x MI300X.
#
# The human starts the host and authorizes the paid run. This script never
# provisions a VM, never uses H100, and never downloads a full corpus. It
# stages a small admitted pilot, runs the native qualification gate, and then
# performs one bounded RFT update.
#
# Usage on the MI300X host:
#   WORKDIR=/data/terminus11 bash terminus_1_1/run_mi300x.sh
#
# Optional:
#   PER_SOURCE=25 MAX_RFT_UPDATES=1 BATCH_RECORDS=1
#   PY=/data/terminus11/venv/bin/python
#   REPO_DIR=/data/terminus11/repo

WORKDIR="${WORKDIR:-/data/terminus11}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${PY:-$WORKDIR/venv/bin/python}"
BUCKET="${BUCKET:-nemotron-training-data-us-east-1}"
RELEASE_PREFIX="${RELEASE_PREFIX:-spark-cpt/antidoom-opd-20261206/release-format-20261206/model/}"
PER_SOURCE="${PER_SOURCE:-0}"
SCALE="${SCALE:-1}"
MAX_RFT_UPDATES="${MAX_RFT_UPDATES:-1}"
BATCH_RECORDS="${BATCH_RECORDS:-1}"
CONTEXT="${CONTEXT:-32768}"

export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS=1

mkdir -p "$WORKDIR/logs"

if [[ ! -x "$PY" ]]; then
  echo "[0/8] create environment"
  WORKDIR="$WORKDIR" bash "$REPO_DIR/terminus_1_1/setup_mi300x.sh"
  PY="$WORKDIR/venv/bin/python"
fi

echo "[1/8] environment"
"$PY" -c "import torch; assert torch.version.hip, 'ROCm torch required'; assert torch.cuda.device_count()==2, 'exactly two MI300X required'; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpus', torch.cuda.device_count())"

echo "[2/8] download and convert parent"
"$PY" -m terminus_1_1.convert_parent \
  --bucket "$BUCKET" --prefix "$RELEASE_PREFIX" \
  --init "$WORKDIR/init" --weights "$WORKDIR/parent.pt" --context "$CONTEXT"

echo "[3/8] stage pilot"
"$PY" -m terminus_1_1.stage_pilot \
  --bucket "$BUCKET" --output "$WORKDIR/pilot" \
  --per-source "$PER_SOURCE" --scale "$SCALE"

echo "[4/8] prepare campaign config"
"$PY" -m terminus_1_1.campaign prepare \
  --root "$WORKDIR/campaign" \
  --source "$REPO_DIR" \
  --repository "$REPO_DIR" \
  --init "$WORKDIR/init" \
  --weights "$WORKDIR/parent.pt" \
  --tokenizer "$WORKDIR/init/tokenizer.json" \
  --template "$WORKDIR/init/chat_template.jinja" \
  --data "$WORKDIR/pilot"

echo "[5/8] bind immediate pilot window"
"$PY" -m terminus_1_1.prepare_pilot \
  --config "$WORKDIR/campaign/config.draft.json" \
  --output "$WORKDIR/campaign/config.pilot.json" \
  --max-rft-updates "$MAX_RFT_UPDATES" \
  --batch-records "$BATCH_RECORDS"

echo "[6/8] CPU preflight"
"$PY" -m terminus_1_1.qualify_native \
  --config "$WORKDIR/campaign/config.pilot.json" \
  --records "$WORKDIR/pilot/prepared/records.jsonl" --dry-run

echo "[7/8] native qualification"
torchrun --standalone --nproc-per-node=2 \
  -m terminus_1_1.qualify_native \
  --config "$WORKDIR/campaign/config.pilot.json" \
  --records "$WORKDIR/pilot/prepared/records.jsonl" \
  --output "$WORKDIR/campaign/qualification"

echo "[8/8] authorize and run one bounded RFT update"
"$PY" -m terminus_1_1.campaign qualify \
  --config "$WORKDIR/campaign/config.pilot.json" \
  --native-receipt "$WORKDIR/campaign/qualification/native-receipt.json" \
  --human-authorized

torchrun --standalone --nproc-per-node=2 \
  -m terminus_1_1.campaign_runtime \
  --config "$WORKDIR/campaign/config.qualified.json" \
  --records "$WORKDIR/pilot/prepared/records.jsonl"

echo "[done] inspect $WORKDIR/campaign/run/events.jsonl and driver-state.json"
