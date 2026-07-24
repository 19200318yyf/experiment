#!/usr/bin/env bash
# Phase7 UPU 队列：protocol_dev_v2 · 50轮 · Linear/同预算 · Accuracy 选模
# 格式：METHOD TASK SEED [EXTRA_ARGS...]
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE7="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE7/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE_FILE="${1:-$PHASE7/jobs/queue_main.txt}"
LOG_DIR="$PHASE7/logs"
RUNS_DIR="$PHASE7/runs"
mkdir -p "$LOG_DIR" "$RUNS_DIR"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export ROUNDS="${ROUNDS:-50}"
export EPOCHS="${EPOCHS:-50}"
export PRIMARY_METRIC="${PRIMARY_METRIC:-accuracy}"
export RUN_PROFILE="${RUN_PROFILE:-r50lin_v2fp}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"

cd "$FLFD_ROOT"
echo "[$(date '+%F %T')] phase7 UPU run_queue 开始: $QUEUE_FILE (rounds=$ROUNDS epochs=$EPOCHS profile=$RUN_PROFILE)"

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^# ]] && continue
  read -r METHOD TASK SEED EXTRA <<< "$line"
  EXTRA_ARGS=()
  if [[ -n "${EXTRA:-}" && "$EXTRA" != "-" ]]; then
    read -ra EXTRA_ARGS <<< "$EXTRA"
  fi
  echo "[$(date '+%F %T')] >>> method=$METHOD task=$TASK seed=$SEED"
  "$VENV" "$WS/code/baselines/run_phase5.py" \
    --method "$METHOD" \
    --eval-protocol participating \
    --task "$TASK" \
    --seed "$SEED" \
    --rounds "$ROUNDS" \
    --epochs "$EPOCHS" \
    --primary-metric "$PRIMARY_METRIC" \
    --run-profile "$RUN_PROFILE" \
    --output-dir "$RUNS_DIR" \
    --quiet \
    "${EXTRA_ARGS[@]}" || echo "[$(date '+%F %T')] !!! 任务失败: $line"
  echo "[$(date '+%F %T')] <<< 完成"
done < "$QUEUE_FILE"

echo "[$(date '+%F %T')] phase7 run_queue 结束: $QUEUE_FILE"
