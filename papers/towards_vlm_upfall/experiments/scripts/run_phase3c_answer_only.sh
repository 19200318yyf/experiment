#!/usr/bin/env bash
# 实验 C：answer-only SFT，1 帧，3 seeds
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"

python papers/towards_vlm_upfall/code/data/build_sft_jsonl.py \
  --task binary --caption-source template_v1 --assistant-mode answer_only

for SEED in 42 43 44; do
  echo "[$(date -Iseconds)] Phase3C answer_only seed=$SEED 开始"
  python papers/towards_vlm_upfall/code/run_towards.py \
    --tier adapted_sft \
    --method qwen2vl_sft_upfall \
    --task binary \
    --seed "$SEED" \
    --input-frames 1 \
    --assistant-mode answer_only \
    --train \
    --quiet \
    2>&1 | tee "$LOG_DIR/phase3c_answer_only_s${SEED}.log"
  echo "[$(date -Iseconds)] Phase3C answer_only seed=$SEED 完成"
done
python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
