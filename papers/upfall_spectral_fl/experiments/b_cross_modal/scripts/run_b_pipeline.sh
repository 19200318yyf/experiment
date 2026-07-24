#!/usr/bin/env bash
# B 系列跨模态实验：B0(A1L-I-MD) → B1(+蒸馏) → B2(+联邦原型)
# 独立模块，不影响主 proposed 轨道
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
LOG_DIR="$WS/experiments/b_cross_modal/archive"
mkdir -p "$LOG_DIR"

LOG_FILE="$LOG_DIR/b_pipeline_$(date '+%Y%m%d_%H%M%S').log"

echo "=== B 系列 FedAvg 训练 (GPU=$GPU) ===" | tee "$LOG_FILE"
echo "日志: $LOG_FILE" | tee -a "$LOG_FILE"

for seed in "${SEEDS[@]}"; do
  for variant in "${VARIANTS[@]}"; do
    echo "[$(date '+%H:%M:%S')] 开始 $variant fedavg seed=$seed" | tee -a "$LOG_FILE"
    CUDA_VISIBLE_DEVICES="$GPU" "$VENV" "$WS/code/proposed/b_experiments/run_b.py" \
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

echo "=== 训练完成，开始 robust checkpoint 缺失评估 ===" | tee -a "$LOG_FILE"
CUDA_VISIBLE_DEVICES="$GPU" "$VENV" "$WS/code/proposed/b_experiments/run_b_eval.py" \
  --phase-ckpt "$PHASE" \
  --ckpt-type robust \
  --variants B0MD,B1MD,B2MD \
  --algorithm fedavg 2>&1 | tee -a "$LOG_FILE"

echo "=== B 系列全流程完成 ===" | tee -a "$LOG_FILE"
