#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE/pids/background.pid"
mkdir -p "$PHASE/pids" "$PHASE/logs" "$PHASE/runs"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if kill -0 "$OLD_PID" 2>/dev/null; then
    COMMAND="$(ps -p "$OLD_PID" -o args= 2>/dev/null || true)"
    if [[ "$COMMAND" == *"phase9_method_refinement/scripts/run_all.sh"* ]]; then
      echo "本阶段任务已在运行 PID=$OLD_PID"
      echo "日志: $PHASE/logs/run_all_$(date +%Y%m%d).log"
      exit 1
    fi
    echo "PID 文件指向其他进程，拒绝覆盖: PID=$OLD_PID" >&2
    exit 2
  fi
  rm -f "$PID_FILE"
fi

nohup bash "$SCRIPT_DIR/run_all.sh" >/dev/null 2>&1 &
NEW_PID=$!
echo "$NEW_PID" > "$PID_FILE"
echo "已后台启动 PID=$NEW_PID"
echo "日志: $PHASE/logs/run_all_$(date +%Y%m%d).log"
echo "输出: $PHASE/runs"
