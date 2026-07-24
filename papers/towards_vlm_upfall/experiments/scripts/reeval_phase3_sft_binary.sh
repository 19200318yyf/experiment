#!/usr/bin/env bash
# 仅重评 Phase 3：加载已有 LoRA checkpoint，不重新训练
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../../.." && pwd)"
cd "$ROOT"
source .venv/bin/activate
CKPT_ROOT=papers/towards_vlm_upfall/experiments/checkpoints
LOG_DIR=papers/towards_vlm_upfall/experiments/logs
mkdir -p "$LOG_DIR"

for SEED in 42 43 44; do
  CKPT="$CKPT_ROOT/qwen2vl_sft_upfall_binary_s${SEED}"
  echo "[$(date -Iseconds)] 重评 seed=$SEED checkpoint=$CKPT"
  python papers/towards_vlm_upfall/code/run_towards.py \
    --tier adapted_sft \
    --method qwen2vl_sft_upfall \
    --task binary \
    --seed "$SEED" \
    --checkpoint "$CKPT" \
    --quiet \
    2>&1 | tee "$LOG_DIR/phase3_reeval_s${SEED}.log"
done

python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py
