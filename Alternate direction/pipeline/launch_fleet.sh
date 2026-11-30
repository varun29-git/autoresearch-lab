#!/bin/bash
# Launch one translation worker per GPU; disjoint shard ownership across workers.
# usage: launch_fleet.sh <data_root> <num_gpus> [quant] [limit_per_lang]
set -euo pipefail
DATA=$1
NGPU=$2
QUANT=${3:-fp8_per_channel}
LIMIT=${4:-0}
export VLLM_ROCM_USE_AITER=1
export HF_TOKEN="${HF_TOKEN:?set HF_TOKEN}"

for g in $(seq 0 $((NGPU - 1))); do
  (setsid nohup env CUDA_VISIBLE_DEVICES=$g HIP_VISIBLE_DEVICES=$g \
    python3 pipeline/translate_worker.py \
      --data-root "$DATA/cascade_indic" \
      --outdir "$DATA/translated" \
      --quant "$QUANT" --limit "$LIMIT" \
      --shard-stride "$NGPU" --shard-offset "$g" \
    > "$DATA/translated/worker_$g.log" 2>&1 < /dev/null &)
done
echo "fleet launched: $NGPU workers, stride=$NGPU, disjoint shards"
