#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE/pids/run_all.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "Phase 10 has not been launched"
  exit 1
fi
PID="$(cat "$PID_FILE")"
if [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
  echo "running pid=$PID"
else
  echo "not running pid=$PID"
fi

LATEST_LOG="$(find "$PHASE/logs" -maxdepth 1 -type f -name 'run_all_*.log' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2-)"
if [[ -n "$LATEST_LOG" && -f "$LATEST_LOG" ]]; then
  echo "log=$LATEST_LOG"
  tail -n 30 "$LATEST_LOG"
fi

