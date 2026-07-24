#!/usr/bin/env bash
# 实验 D：1-frame SFT 最佳模型 sanity（blank + shuffled frame-event）
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate

CKPT=/home/shaokun/FL-FD/papers/towards_vlm_upfall/experiments/checkpoints/qwen2vl_sft_upfall_binary_s42
python papers/towards_vlm_upfall/code/eval/sanity_checks.py \
  --method qwen2vl_sft_upfall \
  --checkpoint "$CKPT" \
  --input-frames 1 \
  --checks blank,shuffled
