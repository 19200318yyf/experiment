#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE8="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE8/pids/background.pid"
mkdir -p "$PHASE8/pids" "$PHASE8/logs"
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Phase8 已在运行 PID=$(cat "$PID_FILE")"
  exit 1
fi
LOG="$PHASE8/logs/background_$(date +%Y%m%d_%H%M%S).log"
nohup bash "$SCRIPT_DIR/run_all.sh" >> "$LOG" 2>&1 &
echo $! > "$PID_FILE"
echo "Phase8 后台启动 PID=$(cat "$PID_FILE")"
echo "日志: $LOG"
