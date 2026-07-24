#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE8="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE8/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE="${1:-$PHASE8/jobs/queue_robustness.txt}"
RUNS="$PHASE8/runs"
mkdir -p "$RUNS" "$PHASE8/logs"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"

cd "$FLFD_ROOT"
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^# ]] && continue
  read -r METHOD TASK SEED EXTRA <<< "$line"
  EXTRA_ARGS=()
  if [[ -n "${EXTRA:-}" && "$EXTRA" != "-" ]]; then
    read -ra EXTRA_ARGS <<< "$EXTRA"
  fi
  PROTO="${EVAL_PROTOCOL:-participating}"
  PROFILE="${RUN_PROFILE:-r50lin_v2fp}"
  if [[ "$PROTO" == "final_v2" ]]; then
    PROFILE="r50lin_finalv2"
  fi
  echo "[$(date '+%F %T')] >>> $METHOD $TASK s$SEED proto=$PROTO"
  "$VENV" "$WS/code/baselines/run_phase5.py" \
    --method "$METHOD" \
    --eval-protocol "$PROTO" \
    --task "$TASK" \
    --seed "$SEED" \
    --rounds 50 \
    --epochs 50 \
    --primary-metric accuracy \
    --run-profile "$PROFILE" \
    --output-dir "$RUNS" \
    --quiet \
    "${EXTRA_ARGS[@]}" || echo "!!! 失败: $line"
done < "$QUEUE"
