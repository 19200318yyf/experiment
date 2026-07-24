#!/usr/bin/env bash
# 阶段1：Linear 公平表（128→11 Linear 头）
# IMUL / VIDEOL / A0L / A1L / A1LI × Centralized/FedAvg × seed 42/43/44
# 用法：bash run_linear_fair_table.sh
# 后台：nohup bash run_linear_fair_table.sh > ../../archive/linear_fair_table.log 2>&1 &
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_linear_fair_table"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)
VARIANTS=(IMUL VIDEOL A0L A1L A1LI)

echo "=== 阶段1：Linear 公平表 ==="
echo "工作区: $WS"
echo "轮数: $ROUNDS，种子: ${SEEDS[*]}，变体: ${VARIANTS[*]}"
echo "分类头: Linear(128→11)，保存 checkpoint + 预测 + 混淆矩阵"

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
        --save-artifacts \
        --quiet
    done
  done
done

echo "=== 完成 $(( ${#SEEDS[@]} * ${#VARIANTS[@]} * 2 )) runs ==="
