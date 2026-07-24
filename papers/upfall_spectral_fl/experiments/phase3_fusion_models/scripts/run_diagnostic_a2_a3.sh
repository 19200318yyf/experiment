#!/usr/bin/env bash
# A2/A3-v3 最小诊断：Centralized + FedAvg × seed 42/43/44（A1 结果复用 phase3_diagnostic）
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_diagnostic_v3"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

echo "=== A2/A3-v3 诊断（段内 8 步 FFT）==="
for seed in "${SEEDS[@]}"; do
  for variant in A2 A3; do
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
echo "=== 完成 12 runs，请用 summarize_diagnostic_v3.py 汇总配对差值 ==="
