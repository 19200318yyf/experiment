#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE5="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE5/pids/phase5_background.pid"
LOG_DIR="$PHASE5/logs"
mkdir -p "$LOG_DIR" "$PHASE5/pids"
QUEUE_FILE="${1:-$PHASE5/jobs/queue_phase0_smoke.txt}"
LOG_FILE="$LOG_DIR/background_$(date +%Y%m%d).log"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "已有任务运行中 (PID=$(cat "$PID_FILE"))，拒绝重复启动"
  exit 1
fi

nohup bash "$SCRIPT_DIR/run_queue.sh" "$QUEUE_FILE" >> "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "后台已启动 PID=$(cat "$PID_FILE")"
echo "日志: $LOG_FILE"
