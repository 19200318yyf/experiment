#!/usr/bin/env bash
# Phase 4：MiniCPM-V 11 类 SFT（8 帧，冻结视觉 + LLM LoRA，3 seeds）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

for SEED in 42 43 44; do
  echo "[$(date -Iseconds)] Phase4 MiniCPM SFT seed=$SEED 开始"
  python papers/towards_vlm_upfall/code/run_towards.py \
    --tier adapted_sft \
    --method minicpm_sft_upfall \
    --task multiclass \
    --seed "$SEED" \
    --input-frames 8 \
    --assistant-mode template_thinking \
    --train \
    --quiet \
    2>&1 | tee "$LOG_DIR/phase4_minicpm_s${SEED}.log"
  echo "[$(date -Iseconds)] Phase4 MiniCPM SFT seed=$SEED 完成"
done
python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
