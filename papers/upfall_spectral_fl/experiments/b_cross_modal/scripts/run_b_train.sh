#!/usr/bin/env bash
# 仅训练 B 系列（不含评估）
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools:$WS/code/proposed"

PHASE="b_cross_modal"
ROUNDS="${ROUNDS:-50}"
GPU="${CUDA_VISIBLE_DEVICES:-1}"
SEEDS=(42 43 44)
VARIANTS=(B0MD B1MD B2MD)

for seed in "${SEEDS[@]}"; do
  for variant in "${VARIANTS[@]}"; do
    echo "[$(date '+%H:%M:%S')] $variant fedavg seed=$seed"
    CUDA_VISIBLE_DEVICES="$GPU" "$VENV" "$WS/code/proposed/b_experiments/run_b.py" \
      --phase "$PHASE" \
      --protocol dev \
      --variant "$variant" \
      --algorithm fedavg \
      --seed "$seed" \
      --rounds "$ROUNDS" \
      --batch-size 4 \
      --local-epochs 3 \
      --quiet
  done
done
