#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE6="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE6/pids/phase6_614_background.pid"
LOG_DIR="$PHASE6/logs"
mkdir -p "$LOG_DIR" "$PHASE6/pids"
QUEUE_FILE="${1:-$PHASE6/jobs/queue_main.txt}"
LOG_FILE="$LOG_DIR/background_$(date +%Y%m%d).log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "已有 phase6_614 任务运行中 (PID=$(cat "$PID_FILE"))，拒绝重复启动"
  exit 1
fi

nohup bash "$SCRIPT_DIR/run_queue.sh" "$QUEUE_FILE" >> "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "后台已启动 PID=$(cat "$PID_FILE")"
echo "日志: $LOG_FILE"
echo "队列: $QUEUE_FILE"
