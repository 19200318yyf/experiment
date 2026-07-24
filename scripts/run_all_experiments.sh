#!/usr/bin/env bash
# Queue all paper experiments sequentially (one GPU job at a time).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RUNS="${1:-10}"
MODES=("TS+C1" "TS+C2" "TS" "C1" "C2")
TASKS=("binary" "multiclass")

mkdir -p logs outputs

echo "Sequential experiments. Runs per job: $RUNS"
echo "GPU: CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}"
echo ""

for task in "${TASKS[@]}"; do
  for mode in "${MODES[@]}"; do
    echo ">>> Running $task / $mode"
    bash scripts/run_foreground.sh "$task" "$mode" "$RUNS" || \
      echo "Warning: job $task/$mode exited with non-zero status"
    echo ""
  done
done

echo "All experiments finished."
bash scripts/status.sh
