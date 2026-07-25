#!/usr/bin/env bash
set -u

PHASE="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$PHASE/pids/background.pid"
LOG="$(find "$PHASE/logs" -maxdepth 1 -type f -name 'run_all_*.log' -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -1 | cut -d' ' -f2-)"

echo "=== phase9_method_refinement 状态 ==="
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "运行中 PID=$(cat "$PID_FILE")"
else
  echo "未运行"
fi
echo "已生成 run 目录: $(find "$PHASE/runs" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)"
if [[ -n "$LOG" ]]; then
  echo "最新日志: $LOG"
  tail -18 "$LOG" 2>/dev/null || true
else
  echo "(暂无日志)"
fi
if [[ -f "$PHASE/generated/selected_method.json" ]]; then
  echo "最终方案选择文件: $PHASE/generated/selected_method.json"
fi
