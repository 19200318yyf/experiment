#!/usr/bin/env bash
# 模态贡献与主次关系消融：IMU / VIDEO / A0 / A1V / A1I × Centralized/FedAvg × seed 42/43/44
# 用法：bash run_modality_ablation.sh
# 后台：nohup bash run_modality_ablation.sh > ../../archive/modality_ablation.log 2>&1 &
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_modality_ablation"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)
# M0=IMU, M1=VIDEO, M2=A0, M3=A1V, M4=A1I
VARIANTS=(IMU VIDEO A0 A1V A1I)

echo "=== 模态消融：单模态 + LateConcat + A1V + A1I ==="
echo "工作区: $WS"
echo "轮数: $ROUNDS，种子: ${SEEDS[*]}，变体: ${VARIANTS[*]}"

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

echo "=== 完成 $(( ${#SEEDS[@]} * ${#VARIANTS[@]} * 2 )) runs ==="
