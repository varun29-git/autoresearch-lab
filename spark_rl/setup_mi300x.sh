#!/usr/bin/env bash
set -euo pipefail

# Bootstrap the clean 2026 Spark RL + Agentic + MOPD runtime on 2x AMD MI300X.
# Reuses container ROCm torch/aiter/vllm via host_site.pth without reinstalling CUDA wheels.

WORKDIR="${WORKDIR:-/data/spark_rl_2026}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV="${VENV:-$WORKDIR/venv}"
mkdir -p "$WORKDIR" "$WORKDIR/logs"

SYS_PY=""
for cand in python3 /opt/venv/bin/python3 /usr/bin/python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch; assert torch.version.hip" >/dev/null 2>&1; then
    SYS_PY="$(command -v "$cand")"
    break
  fi
done
if [[ -z "$SYS_PY" ]]; then
  echo "[setup] fatal: ROCm torch interpreter not found" >&2
  exit 1
fi
echo "[setup] ROCm Python: $SYS_PY"

if [[ ! -x "$VENV/bin/python" ]]; then
  "$SYS_PY" -m venv --system-site-packages "$VENV"
fi
PY="$VENV/bin/python"

# Inherit ROCm host site-packages cleanly and block torch/triton/aiter clobbering.
SITE_DIR="$("$PY" -c "import site; print(site.getsitepackages()[0])")"
HOST_SITES="$("$SYS_PY" -c "import site; print('\n'.join(site.getsitepackages()))")"
printf '%s\n' "$HOST_SITES" > "$SITE_DIR/host_site.pth"
echo "$REPO_DIR" > "$SITE_DIR/spark_rl_repo.pth"

"$PY" - << 'PYEOF' > "$WORKDIR/rocm_constraints.txt"
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "triton", "aiter", "vllm"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except Exception:
        pass
PYEOF

"$PY" -m pip install --no-deps --upgrade-strategy only-if-needed -q boto3 safetensors tokenizers transformers datasets jsonschema math-verify sacrebleu 2>/dev/null || \
  "$PY" -m pip install -c "$WORKDIR/rocm_constraints.txt" -q boto3 safetensors tokenizers transformers datasets jsonschema math-verify sacrebleu || true

if [[ ! -d "$WORKDIR/open-instruct" ]]; then
  git clone --depth 1 https://github.com/allenai/open-instruct.git "$WORKDIR/open-instruct" 2>/dev/null || true
fi
if [[ -d "$WORKDIR/open-instruct" ]]; then
  echo "$WORKDIR/open-instruct" > "$SITE_DIR/open_instruct.pth"
fi

"$PY" - << 'PYEOF'
import torch, spark_rl
print("[setup] torch:", torch.__version__, "hip:", torch.version.hip, "gpus:", torch.cuda.device_count())
assert torch.version.hip and torch.cuda.device_count() == 2, "Requires 2x MI300X GPUs"
from spark_rl.harness import stress_test_sandbox
res = stress_test_sandbox(workers=4)
assert res["ok"], f"Sandbox smoke failed: {res}"
print("[setup] sandbox smoke:", res)
PYEOF
