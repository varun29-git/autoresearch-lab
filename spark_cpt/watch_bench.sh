#!/usr/bin/env bash
set -euo pipefail

# Unsuspend the Terminus benchmark job when the AntiDoom v3 job completes.
# Runs on the workstation with kubectl; it never touches the GPUs directly.
#
# Usage:
#   bash spark_cpt/watch_bench.sh
#
# Optional:
#   ANTIDOOM_JOB=antidoom-v3-mi300x BENCH_JOB=terminus-bench-20261209

export KUBECONFIG="${KUBECONFIG:-$HOME/.kube/sias-config}"
ANTIDOOM_JOB="${ANTIDOOM_JOB:-antidoom-v3-mi300x}"
BENCH_JOB="${BENCH_JOB:-terminus-bench-20261209}"
NAMESPACE="${NAMESPACE:-sias}"

while true; do
  complete=$(kubectl get job "$ANTIDOOM_JOB" -n "$NAMESPACE" \
    -o jsonpath='{.status.conditions[?(@.type=="Complete")].status}' 2>/dev/null || true)
  failed=$(kubectl get job "$ANTIDOOM_JOB" -n "$NAMESPACE" \
    -o jsonpath='{.status.conditions[?(@.type=="Failed")].status}' 2>/dev/null || true)
  if [[ "$complete" == "True" ]]; then
    kubectl patch job "$BENCH_JOB" -n "$NAMESPACE" --type merge \
      -p '{"spec":{"suspend":false}}'
    echo "unsuspended $BENCH_JOB"
    exit 0
  fi
  if [[ "$failed" == "True" ]]; then
    echo "antidoom job failed; benchmark job remains suspended" >&2
    exit 1
  fi
  sleep 60
done
