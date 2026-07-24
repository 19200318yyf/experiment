#!/usr/bin/env bash
# 阶段3：Modality Dropout 训练 A0LMD / A1LIMD
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_modality_dropout"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)
VARIANTS=(A0LMD A1LIMD)

echo "=== Modality Dropout 训练 p=0.3 ==="
for seed in "${SEEDS[@]}"; do
  for variant in "${VARIANTS[@]}"; do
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
