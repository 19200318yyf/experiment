#!/usr/bin/env bash
# Phase 4 扩展：11 类 SFT 消融（gemini_v1 / answer_only / 8帧 / MiniCPM），各 3 seeds
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"
mkdir -p papers/towards_vlm_upfall/experiments/phase4_sft_11class/runs

echo "[$(date -Iseconds)] 生成缺失 SFT JSONL..."
python papers/towards_vlm_upfall/code/data/build_sft_jsonl.py \
  --task multiclass --caption-source gemini_v1 --assistant-mode template_thinking
python papers/towards_vlm_upfall/code/data/build_sft_jsonl.py \
  --task multiclass --caption-source template_v1 --assistant-mode answer_only

run_job() {
  local TAG="$1"
  shift
  for SEED in 42 43 44; do
    echo "[$(date -Iseconds)] Phase4 扩展 ${TAG} seed=${SEED} 开始"
    python papers/towards_vlm_upfall/code/run_towards.py \
      "$@" \
      --tier adapted_sft \
      --task multiclass \
      --seed "$SEED" \
      --train \
      --quiet \
      2>&1 | tee "$LOG_DIR/phase4_ext_${TAG}_s${SEED}.log"
    echo "[$(date -Iseconds)] Phase4 扩展 ${TAG} seed=${SEED} 完成"
  done
}

# 1) gemini_v1 caption
run_job gemini_v1 \
  --method qwen2vl_sft_upfall \
  --caption-source gemini_v1 \
  --assistant-mode template_thinking \
  --input-frames 1

# 2) answer_only 消融
run_job answer_only \
  --method qwen2vl_sft_upfall \
  --caption-source template_v1 \
  --assistant-mode answer_only \
  --input-frames 1

# 3) 8 帧 SFT
run_job f8 \
  --method qwen2vl_sft_upfall \
  --caption-source template_v1 \
  --assistant-mode template_thinking \
  --input-frames 8

# 4) MiniCPM SFT（默认 8 帧）
run_job minicpm \
  --method minicpm_sft_upfall \
  --caption-source template_v1 \
  --assistant-mode template_thinking \
  --input-frames 8

echo "[$(date -Iseconds)] 汇总 VLM 基线表..."
python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
echo "[$(date -Iseconds)] Phase4 扩展全部完成"
