#!/usr/bin/env bash
# Phase 5：MiniCPM class-weight SFT（fall_focus，5 epoch，8 帧）
# 11 类 + 二分类，各 3 seeds
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

COMMON=(
  --tier adapted_sft
  --method minicpm_sft_upfall
  --input-frames 8
  --assistant-mode template_thinking
  --class-weight fall_focus
  --sft-epochs 5
  --train
  --quiet
)

run_task() {
  local TASK="$1"
  local TAG="$2"
  for SEED in 42 43 44; do
    echo "[$(date -Iseconds)] Phase5 ${TAG} seed=${SEED} 开始"
    python papers/towards_vlm_upfall/code/run_towards.py \
      "${COMMON[@]}" \
      --task "$TASK" \
      --seed "$SEED" \
      2>&1 | tee "$LOG_DIR/phase5_${TAG}_s${SEED}.log"
    echo "[$(date -Iseconds)] Phase5 ${TAG} seed=${SEED} 完成"
  done
}

run_task multiclass minicpm_cw_mc
run_task binary minicpm_cw_bin

python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
echo "[$(date -Iseconds)] Phase5 MiniCPM class-weight 全部完成"
