#!/usr/bin/env bash
# 最小诊断：A0/A1 × Centralized/Correct FedAvg（修复后训练器 v2）
# 用法：bash run_diagnostic_a0_a1.sh
# 后台：nohup bash run_diagnostic_a0_a1.sh > ../../archive/diagnostic_a0_a1.log 2>&1 &
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_diagnostic"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

echo "=== 诊断批次：A0/A1，训练器 v2 ==="
echo "工作区: $WS"
echo "轮数: $ROUNDS，种子: ${SEEDS[*]}"

for seed in "${SEEDS[@]}"; do
  for variant in A0 A1; do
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
        --local-epochs 3
    done
  done
done

echo "=== 诊断完成：共 $(( ${#SEEDS[@]} * 2 * 2 )) runs ==="
