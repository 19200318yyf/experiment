#!/usr/bin/env bash
# B2P-MD：B0 + 联邦原型单独消融（FedAvg × 3 seeds + robust 缺失评估）
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools:$WS/code/proposed"

PHASE="b_cross_modal_b2p"
ROUNDS="${ROUNDS:-50}"
GPU="${CUDA_VISIBLE_DEVICES:-2}"
SEEDS=(42 43 44)
LOG_DIR="$WS/experiments/b_cross_modal/archive"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/b2p_pipeline_$(date '+%Y%m%d_%H%M%S').log"

echo "=== B2P-MD FedAvg 训练 (GPU=$GPU) ===" | tee "$LOG_FILE"

for seed in "${SEEDS[@]}"; do
  echo "[$(date '+%H:%M:%S')] B2PMD fedavg seed=$seed" | tee -a "$LOG_FILE"
  CUDA_VISIBLE_DEVICES="$GPU" "$VENV" "$WS/code/proposed/b_experiments/run_b.py" \
    --phase "$PHASE" \
    --protocol dev \
    --variant B2PMD \
    --algorithm fedavg \
    --seed "$seed" \
    --rounds "$ROUNDS" \
    --batch-size 4 \
    --local-epochs 3 \
    --quiet 2>&1 | tee -a "$LOG_FILE"
done

echo "=== B2P robust checkpoint 缺失评估 ===" | tee -a "$LOG_FILE"
CUDA_VISIBLE_DEVICES="$GPU" "$VENV" "$WS/code/proposed/b_experiments/run_b_eval.py" \
  --phase-ckpt "$PHASE" \
  --phase-eval "${PHASE}_video_missing_robust" \
  --ckpt-type robust \
  --variants B2PMD \
  --algorithm fedavg 2>&1 | tee -a "$LOG_FILE"

echo "=== B2P 完成 ===" | tee -a "$LOG_FILE"
