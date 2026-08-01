#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE/pids/adam_aligned.pid"
EXPECTED=310

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
    echo "running pid=$PID"
  else
    echo "not running pid=$PID"
  fi
else
  echo "Adam-aligned rerun has not been launched"
fi

COMPLETED="$(find "$PHASE/runs_adam_aligned" -type f -name result.json 2>/dev/null | wc -l | tr -d ' ')"
echo "training results: $COMPLETED/$EXPECTED"

LATEST_LOG="$(find "$PHASE/logs" -maxdepth 1 -type f -name 'adam_aligned_*.log' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
if [[ -n "$LATEST_LOG" && -f "$LATEST_LOG" ]]; then
  echo "log=$LATEST_LOG"
  tail -n 40 "$LATEST_LOG"
fi
