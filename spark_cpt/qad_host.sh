#!/usr/bin/env bash
# Human-invoked existing-host preparation/start; never provisions a machine.
set -euo pipefail
action=${1:-help}
campaign_root=${2:-}
if [[ ! $action =~ ^(build|stage|start|recover|benchmark)$ || -z $campaign_root ]]; then
  echo "usage: bash source/spark_cpt/qad_host.sh {build|stage|start|recover|benchmark} ABSOLUTE_CAMPAIGN_ROOT" >&2
  exit 2
fi
campaign_root=$(realpath "$campaign_root")
[[ -f "$campaign_root/campaign.json" && -d "$campaign_root/source" ]]
image=ci1-spark-int2:20261205
verifier=ci1-qat-code-verifier:20261205
if [[ $action == build ]]; then
  # Empty build contexts prevent corpora or scoped access files entering images.
  docker build -t "$verifier" - < "$campaign_root/Verifier.Dockerfile"
  docker build -t "$image" - < "$campaign_root/Training.Dockerfile"
  docker image inspect "$image" "$verifier" > "$campaign_root/images.json"
  exit
fi
[[ -d /dev/dri && -c /dev/kfd ]]
docker image inspect "$image" "$verifier" >/dev/null
mkdir -p "$campaign_root/runtime/cache/aiter" "$campaign_root/runtime/cache/triton"
extra=()
if [[ $action == benchmark || $action == start ]]; then
  # Trusted controller launches isolated verifier children; children never receive this socket.
  extra+=(--mount type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock)
fi
docker run --rm --init --name ci1-spark-int2-controller --ipc=host --network=host \
  --device=/dev/kfd --device=/dev/dri --group-add video --ulimit core=0 --ulimit memlock=-1:-1 \
  --mount "type=bind,src=$campaign_root,dst=$campaign_root" "${extra[@]}" \
  -e "CAMPAIGN_ROOT=$campaign_root" -e "PYTHONPATH=$campaign_root/source" \
  -e "AITER_JIT_DIR=$campaign_root/runtime/cache/aiter" \
  -e "TRITON_CACHE_DIR=$campaign_root/runtime/cache/triton" \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
  -w "$campaign_root/source" "$image" bash -c '
    set -euo pipefail
    mkdir -p "$CAMPAIGN_ROOT/runtime"
    for name in llama.cpp llama-build; do
      target="$CAMPAIGN_ROOT/runtime/$name"
      if [[ ! -e $target ]]; then ln -s "/opt/qad/$name" "$target"; fi
    done
    if [[ $1 == benchmark ]]; then
      exec python -u -m spark_cpt.qad_bench run --root "$CAMPAIGN_ROOT"
    fi
    exec python -u -m spark_cpt.qad_campaign "$1" --root "$CAMPAIGN_ROOT"
  ' -- "$action"
