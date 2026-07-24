#!/usr/bin/env bash
# 实验 6.14 复现队列：50 轮 + Linear 头 + dev_v1 + 11 类 Accuracy 选模
# 格式：METHOD EVAL_PROTOCOL TASK SEED [FOLD|-] [EXTRA_ARGS...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE6="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE6/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE_FILE="${1:-$PHASE6/jobs/queue_main.txt}"
LOG_DIR="$PHASE6/logs"
mkdir -p "$LOG_DIR"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export ROUNDS="${ROUNDS:-50}"
export PRIMARY_METRIC="${PRIMARY_METRIC:-accuracy}"
export RUN_PROFILE="${RUN_PROFILE:-r50lin_devv1}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"

cd "$FLFD_ROOT"
echo "[$(date '+%F %T')] phase6_614 run_queue 开始: $QUEUE_FILE (rounds=$ROUNDS profile=$RUN_PROFILE metric=$PRIMARY_METRIC)"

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
    --rounds "$ROUNDS" \
    --primary-metric "$PRIMARY_METRIC" \
    --run-profile "$RUN_PROFILE" \
    --quiet \
    "${FOLD_ARG[@]}" \
    "${EXTRA_ARGS[@]}" || echo "[$(date '+%F %T')] !!! 任务失败: $line"
  echo "[$(date '+%F %T')] <<< 完成"
done < "$QUEUE_FILE"

echo "[$(date '+%F %T')] phase6_614 run_queue 全部结束"
