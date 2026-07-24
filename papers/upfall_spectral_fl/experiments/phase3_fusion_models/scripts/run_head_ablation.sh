#!/usr/bin/env bash
# A1-MLP vs A1L-Linear 分类头消融 × Centralized/FedAvg × seed 42/43/44
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_head_ablation"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

echo "=== 分类头消融：A1(MLP) vs A1L(Linear) ==="
for seed in "${SEEDS[@]}"; do
  for variant in A1 A1L; do
    for algo in centralized fedavg; do
      echo "[$(date '+%H:%M:%S')] $variant $algo seed=$seed"
      $VENV "$WS/code/proposed/run.py" \
        --phase "$PHASE" \
        --protocol dev \
        --variant "$variant" \
        --algorithm "$algo" \
        --seed "$seed" \
        --rounds "$ROUNDS" \
        --batch-size 4 \
        --local-epochs 3 \
        --quiet
    done
  done
done
echo "=== 完成 12 runs ==="
