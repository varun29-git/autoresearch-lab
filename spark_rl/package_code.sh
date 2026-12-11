#!/usr/bin/env bash
set -euo pipefail

# Package `spark_rl` + shared runtime (`spark_cpt`, `terminus`, `agent_rl`) for 2x MI300X K8s deployment.
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${OUT:-/tmp/spark-rl-code.tar.gz}"
CODE_S3="${CODE_S3:-s3://ci-sias-indic-pipeline/scratch/spark-rl-20261208/code.tar.gz}"

tar -czf "$OUT" -C "$REPO_DIR" \
  --exclude="__pycache__" --exclude="*.pyc" --exclude=".pytest_cache" \
  spark_rl \
  spark_cpt \
  terminus \
  agent_rl \
  production

ls -lh "$OUT"
if [[ "${UPLOAD:-0}" == "1" ]]; then
  aws s3 cp "$OUT" "$CODE_S3"
  echo "[package] uploaded to $CODE_S3"
fi
