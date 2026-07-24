#!/usr/bin/env bash
# Run a single FL-FD experiment in the background (venv-isolated, logged).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

TASK="${1:-multiclass}"
MODE="${2:-TS+C1}"
RUNS="${3:-10}"
ROUNDS="${4:-}"

mkdir -p logs outputs
VENV_PY="$ROOT/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "Virtual env not found. Run: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="logs/${TASK}_${MODE}_${STAMP}.log"
PID_FILE="logs/${TASK}_${MODE}.pid"

CMD=("$VENV_PY" run_experiment.py --task "$TASK" --mode "$MODE" --runs "$RUNS")
if [[ -n "$ROUNDS" ]]; then
  CMD+=(--rounds "$ROUNDS")
fi

echo "Starting background job: ${CMD[*]}"
echo "Log: $LOG_FILE"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
nohup "${CMD[@]}" > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "PID: $(cat "$PID_FILE")"
