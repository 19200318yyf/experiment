#!/usr/bin/env bash
PHASE5="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$PHASE5/pids/phase5_background.pid"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "running (PID=$(cat "$PID_FILE"))"
else
  echo "not running"
fi
echo "--- 最近日志 ---"
tail -20 "$PHASE5/logs"/background_*.log 2>/dev/null || echo "(无)"
