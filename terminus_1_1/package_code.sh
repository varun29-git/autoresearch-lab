#!/usr/bin/env bash
set -euo pipefail

# Package the Terminus 1.1 code (no data, checkpoints, caches or artifacts) and
# optionally upload it to S3 so a fresh MI300X host can bootstrap.
#
# Usage:
#   bash terminus_1_1/package_code.sh
#   UPLOAD=1 BUCKET=sias-indic-pipeline KEY=scratch/terminus11-20261208/code.tar.gz \
#     bash terminus_1_1/package_code.sh

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
OUT="${OUT:-/tmp/terminus11-code.tar.gz}"
UPLOAD="${UPLOAD:-0}"
BUCKET="${BUCKET:-sias-indic-pipeline}"
KEY="${KEY:-scratch/terminus11-20261208/code.tar.gz}"

tar -czf "$OUT" -C "$REPO_DIR" \
  --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='*.pt' --exclude='*.safetensors' --exclude='*.pdf' \
  --exclude='*.log' --exclude='*.aux' --exclude='*.out' \
  --exclude='specialist_rl/inputs' --exclude='specialist_rl/outputs' \
  --exclude='release' \
  terminus terminus_1_1 spark_cpt agent_rl specialist_rl production \
  pyproject.toml docs/TERMINUS_1_1_PREPARATION_RUNBOOK.md

echo "[package] $OUT ($(du -h "$OUT" | cut -f1))"
if [[ "$UPLOAD" == "1" ]]; then
  aws s3 cp "$OUT" "s3://$BUCKET/$KEY"
  echo "[package] s3://$BUCKET/$KEY"
fi
