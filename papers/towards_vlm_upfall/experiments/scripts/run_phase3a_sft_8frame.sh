#!/usr/bin/env bash
# 实验 A：Qwen2-VL SFT 8 帧，3 seeds
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"

INPUT_FRAMES=8
for SEED in 42 43 44; do
  echo "[$(date -Iseconds)] Phase3A f${INPUT_FRAMES} seed=$SEED 开始"
  python papers/towards_vlm_upfall/code/run_towards.py \
    --tier adapted_sft \
    --method qwen2vl_sft_upfall \
    --task binary \
    --seed "$SEED" \
    --input-frames "$INPUT_FRAMES" \
    --max-frames 32 \
    --train \
    --quiet \
    2>&1 | tee "$LOG_DIR/phase3a_f${INPUT_FRAMES}_s${SEED}.log"
  echo "[$(date -Iseconds)] Phase3A f${INPUT_FRAMES} seed=$SEED 完成"
done
python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
