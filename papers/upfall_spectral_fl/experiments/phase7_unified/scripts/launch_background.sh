#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE7="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE7/pids/phase7_background.pid"
LOG_DIR="$PHASE7/logs"
mkdir -p "$LOG_DIR" "$PHASE7/pids" "$PHASE7/runs"

if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "已有 phase7 UPU 任务运行中 (PID=$(cat "$PID_FILE"))，拒绝重复启动"
  exit 1
fi

LOG_FILE="$LOG_DIR/background_$(date +%Y%m%d_%H%M%S).log"
nohup bash "$SCRIPT_DIR/run_all.sh" >> "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "后台已启动 PID=$(cat "$PID_FILE")"
echo "主日志: $LOG_FILE"
echo "全量日志: $LOG_DIR/run_all_$(date +%Y%m%d).log"
echo "队列: jobs/queue_main.txt + queue_tcnte.txt + queue_flfd.txt（共 60 项）"
