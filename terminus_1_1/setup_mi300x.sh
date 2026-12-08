#!/usr/bin/env bash
set -euo pipefail

# Minimal Terminus 1.1 environment on an existing 2x MI300X host.
# The host must already provide a ROCm PyTorch build; this script creates a
# venv that inherits it and installs only the non-torch dependencies.
#
# Usage:
#   WORKDIR=/data/terminus11 bash terminus_1_1/setup_mi300x.sh

WORKDIR="${WORKDIR:-/data/terminus11}"
BOOTSTRAP="${PY_BOOTSTRAP:-python3}"

mkdir -p "$WORKDIR"
if [[ ! -x "$WORKDIR/venv/bin/python" ]]; then
  "$BOOTSTRAP" -m venv --system-site-packages "$WORKDIR/venv"
fi
VPY="$WORKDIR/venv/bin/python"
"$VPY" -m pip install -q --upgrade pip wheel setuptools
"$VPY" -m pip install -q \
  "numpy>=1.26" "safetensors" "tokenizers" "transformers>=4.40" \
  "boto3>=1.28" "pyarrow>=15" "regex" "sentencepiece==0.2.1" \
  "protobuf>=4.25,<7" "pytest"

"$VPY" -c "import torch; assert torch.version.hip, 'ROCm PyTorch is required on the host'; print('torch', torch.__version__, 'hip', torch.version.hip, 'gpus', torch.cuda.device_count())"
echo "[setup] ready: $VPY"
