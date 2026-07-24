#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE8="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE8/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE="${1:-$PHASE8/jobs/queue_flfd_final.txt}"
RUNS="$PHASE8/runs/flfd_final"
mkdir -p "$RUNS"
export PYTHONPATH="$WS/code/tools:$WS/code/flfd"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^# ]] && continue
  read -r TASK SEED <<< "$line"
  OUT="$RUNS/$(date +%Y%m%d_%H%M%S)_flfd_final_v2_TS+C1_${TASK}_s${SEED}"
  echo "[$(date '+%F %T')] FL-FD final_v2 $TASK s$SEED"
  "$VENV" "$WS/code/flfd/run.py" \
    --phase phase8_supplement \
    --protocol final_v2 \
    --task "$TASK" \
    --input-mode TS+C1 \
    --algorithm fedavg \
    --seed "$SEED" \
    --rounds 50 \
    --output-dir "$OUT" || echo "!!! FL-FD final 失败"
done < "$QUEUE"
