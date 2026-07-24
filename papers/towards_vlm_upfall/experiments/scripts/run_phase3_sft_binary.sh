#!/usr/bin/env bash
# Phase 3: qwen2vl_sft_upfall binary，3 seeds（修复 label mask 后重训+评估）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"
for SEED in 42 43 44; do
  echo "[$(date -Iseconds)] Phase3 重训 seed=$SEED 开始"
  python papers/towards_vlm_upfall/code/run_towards.py \
    --tier adapted_sft \
    --method qwen2vl_sft_upfall \
    --task binary \
    --seed "$SEED" \
    --train \
    --quiet \
    2>&1 | tee "$LOG_DIR/phase3_retrain_s${SEED}.log"
  echo "[$(date -Iseconds)] Phase3 重训 seed=$SEED 完成"
done
python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
