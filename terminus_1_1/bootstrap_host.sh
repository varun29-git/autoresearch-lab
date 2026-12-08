#!/usr/bin/env bash
set -euo pipefail

# Bootstrap a fresh 2x MI300X host from the packaged code bundle and run the
# Terminus 1.1 pilot. The human starts the host and authorizes the paid run.
#
# Usage:
#   WORKDIR=/data/terminus11 bash terminus_1_1/bootstrap_host.sh
#
# Optional:
#   CODE_S3=s3://sias-indic-pipeline/scratch/terminus11-20261208/code.tar.gz
#   SCALE=2.5 BATCH_RECORDS=8 MAX_RFT_UPDATES=4

WORKDIR="${WORKDIR:-/data/terminus11}"
CODE_S3="${CODE_S3:-s3://sias-indic-pipeline/scratch/terminus11-20261208/code.tar.gz}"
REPO_DIR="${REPO_DIR:-$WORKDIR/repo}"

mkdir -p "$REPO_DIR"
if [[ ! -f "$REPO_DIR/terminus_1_1/run_mi300x.sh" ]]; then
  if [[ -n "${CODE_URL:-}" ]]; then
    echo "[bootstrap] fetching presigned code URL"
    curl -fSL --retry 4 -o "$WORKDIR/code.tar.gz" "$CODE_URL"
  else
    echo "[bootstrap] fetching $CODE_S3"
    aws s3 cp "$CODE_S3" "$WORKDIR/code.tar.gz"
  fi
  tar -xzf "$WORKDIR/code.tar.gz" -C "$REPO_DIR"
fi

REPO_DIR="$REPO_DIR" WORKDIR="$WORKDIR" \
  SCALE="${SCALE:-1}" BATCH_RECORDS="${BATCH_RECORDS:-1}" \
  MAX_RFT_UPDATES="${MAX_RFT_UPDATES:-1}" \
  bash "$REPO_DIR/terminus_1_1/run_mi300x.sh"
