#!/usr/bin/env bash
# Phase 4：Qwen2-VL 11 类 SFT，1 帧，template_thinking，3 seeds
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"
mkdir -p papers/towards_vlm_upfall/experiments/phase4_sft_11class/runs

for SEED in 42 43 44; do
  echo "[$(date -Iseconds)] Phase4 multiclass seed=$SEED 开始"
  python papers/towards_vlm_upfall/code/run_towards.py \
    --tier adapted_sft \
    --method qwen2vl_sft_upfall \
    --task multiclass \
    --seed "$SEED" \
    --input-frames 1 \
    --assistant-mode template_thinking \
    --train \
    --quiet \
    2>&1 | tee "$LOG_DIR/phase4_multiclass_s${SEED}.log"
  echo "[$(date -Iseconds)] Phase4 multiclass seed=$SEED 完成"
done
python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
