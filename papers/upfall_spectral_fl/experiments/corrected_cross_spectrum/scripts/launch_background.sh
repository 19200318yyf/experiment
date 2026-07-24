#!/usr/bin/env bash
# 仅启动本项目串行队列；不 kill 任何非本 PID 文件的进程
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE/pids/background.pid"
mkdir -p "$PHASE/pids" "$PHASE/logs" "$PHASE/runs"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if kill -0 "$OLD_PID" 2>/dev/null; then
    CMD="$(ps -p "$OLD_PID" -o args= 2>/dev/null || true)"
    if [[ "$CMD" == *"corrected_cross_spectrum/scripts/run_all.sh"* ]]; then
      echo "本项目队列已在运行 PID=$OLD_PID"
      echo "日志: $PHASE/logs/run_all_$(date +%Y%m%d).log"
      exit 1
    fi
  fi
  echo "清除过期 PID 文件"
  rm -f "$PID_FILE"
fi

LOG="$PHASE/logs/background_$(date +%Y%m%d_%H%M%S).log"
nohup bash "$SCRIPT_DIR/run_all.sh" >> "$LOG" 2>&1 &
echo $! > "$PID_FILE"
echo "已启动（串行，一次 1 个 run）PID=$(cat "$PID_FILE")"
echo "监控: tail -f $PHASE/logs/run_all_$(date +%Y%m%d).log"
