#!/usr/bin/env bash
# A3-v4 配对诊断：Centralized + FedAvg × seed 42/43/44（6 runs）
# 代码冻结：A3_v4_detach_bounded_beta_rms + trainer v2_correct_aggregation
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_diagnostic_v4"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

echo "=== A3-v4 配对诊断（6 runs，代码冻结）==="
echo "model_version=A3_v4_detach_bounded_beta_rms"
for seed in "${SEEDS[@]}"; do
  for algo in centralized fedavg; do
    echo "[$(date '+%H:%M:%S')] A3-v4 $algo seed=$seed"
    $VENV "$WS/code/proposed/run.py" \
      --phase "$PHASE" \
      --protocol dev \
      --variant A3 \
      --algorithm "$algo" \
      --seed "$seed" \
      --rounds "$ROUNDS" \
      --batch-size 4 \
      --local-epochs 3
  done
done
echo "=== 完成，运行 summarize_diagnostic_v4.py 汇总 ==="
