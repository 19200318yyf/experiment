#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE7="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE7/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE_FILE="${1:-$PHASE7/jobs/queue_flfd.txt}"
RUNS_DIR="$PHASE7/runs/flfd"
mkdir -p "$RUNS_DIR" "$PHASE7/logs"
export PYTHONPATH="$WS/code/tools:$WS/code/flfd"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
ROUNDS="${ROUNDS:-50}"

cd "$FLFD_ROOT"
echo "[$(date '+%F %T')] phase7 FL-FD 队列开始"

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^# ]] && continue
  read -r TASK SEED <<< "$line"
  STAMP="$(date +%Y%m%d_%H%M%S)"
  OUT="$RUNS_DIR/${STAMP}_phase7_unified_fedavg_TS+C1_${TASK}_s${SEED}_r50lin_v2fp"
  echo "[$(date '+%F %T')] >>> flfd task=$TASK seed=$SEED"
  "$VENV" "$WS/code/flfd/run.py" \
    --phase phase7_unified \
    --protocol dev_v2 \
    --task "$TASK" \
    --input-mode TS+C1 \
    --algorithm fedavg \
    --seed "$SEED" \
    --rounds "$ROUNDS" \
    --output-dir "$OUT" \
    --quiet || echo "[$(date '+%F %T')] !!! FL-FD 失败: $line"
done < "$QUEUE_FILE"

echo "[$(date '+%F %T')] phase7 FL-FD 队列结束"
