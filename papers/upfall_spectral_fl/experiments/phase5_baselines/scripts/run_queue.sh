#!/usr/bin/env bash
# phase5 后台任务：队列串行执行
# 格式：METHOD EVAL_PROTOCOL TASK SEED [FOLD|-] [EXTRA_ARGS...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE5="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE5/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE_FILE="${1:-$PHASE5/jobs/queue_phase0_smoke.txt}"
LOG_DIR="$PHASE5/logs"
mkdir -p "$LOG_DIR"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"

cd "$FLFD_ROOT"
echo "[$(date '+%F %T')] run_queue 开始: $QUEUE_FILE"

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^# ]] && continue
  read -r METHOD EVAL_PROTO TASK SEED FOLD_OR_EXTRA EXTRA <<< "$line"
  FOLD_ARG=()
  EXTRA_ARGS=()
  if [[ -n "${FOLD_OR_EXTRA:-}" && "$FOLD_OR_EXTRA" != "-" ]]; then
    if [[ "$FOLD_OR_EXTRA" =~ ^[0-4]$ ]]; then
      FOLD_ARG=(--fold "$FOLD_OR_EXTRA")
      if [[ -n "${EXTRA:-}" ]]; then
        read -ra EXTRA_ARGS <<< "$EXTRA"
      fi
    else
      read -ra EXTRA_ARGS <<< "$FOLD_OR_EXTRA $EXTRA"
    fi
  fi
  echo "[$(date '+%F %T')] >>> method=$METHOD proto=$EVAL_PROTO task=$TASK seed=$SEED"
  "$VENV" "$WS/code/baselines/run_phase5.py" \
    --method "$METHOD" \
    --eval-protocol "$EVAL_PROTO" \
    --task "$TASK" \
    --seed "$SEED" \
    --rounds "${ROUNDS:-5}" \
    --epochs "${EPOCHS:-20}" \
    --quiet \
    "${FOLD_ARG[@]}" \
    "${EXTRA_ARGS[@]}" || echo "[$(date '+%F %T')] !!! 任务失败: $line"
  echo "[$(date '+%F %T')] <<< 完成"
done < "$QUEUE_FILE"

echo "[$(date '+%F %T')] run_queue 全部结束"
