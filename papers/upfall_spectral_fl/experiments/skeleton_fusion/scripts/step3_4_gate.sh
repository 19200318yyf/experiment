#!/usr/bin/env bash
# 第三、四步：IMU 主导门控 + 频域条件门控
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools:$WS/code/proposed"

PHASE="skeleton_fusion"
ROUNDS="${ROUNDS:-50}"
GPU="${CUDA_VISIBLE_DEVICES:-0}"
SEEDS=(42 43 44)
VARIANTS=(S3GATE S4FGATE)
LOG_DIR="$WS/experiments/skeleton_fusion/archive"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/step3_4_gate_$(date '+%Y%m%d_%H%M%S').log"
echo "=== 骨架实验第三/四步：门控与频域门控 ===" | tee "$LOG_FILE"

for seed in "${SEEDS[@]}"; do
  for variant in "${VARIANTS[@]}"; do
    echo "[$(date '+%H:%M:%S')] 开始 $variant fedavg seed=$seed" | tee -a "$LOG_FILE"
    CUDA_VISIBLE_DEVICES="$GPU" "$VENV" "$WS/code/proposed/skeleton_experiments/run_skeleton.py" \
      --phase "$PHASE" \
      --protocol dev \
      --variant "$variant" \
      --algorithm fedavg \
      --seed "$seed" \
      --rounds "$ROUNDS" \
      --batch-size 4 \
      --local-epochs 3 \
      --quiet 2>&1 | tee -a "$LOG_FILE"
    echo "[$(date '+%H:%M:%S')] 完成 $variant seed=$seed" | tee -a "$LOG_FILE"
  done
done

echo "=== 第三/四步完成，日志: $LOG_FILE ===" | tee -a "$LOG_FILE"
