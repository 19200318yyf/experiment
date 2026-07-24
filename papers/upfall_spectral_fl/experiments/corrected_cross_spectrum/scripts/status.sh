#!/usr/bin/env bash
PHASE="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$PHASE/pids/background.pid"
echo "=== corrected_cross_spectrum 状态 ==="
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "运行中 PID=$(cat "$PID_FILE")"
else
  echo "未在运行"
fi
echo "已完成 runs:"
ls -1 "$PHASE/runs" 2>/dev/null | wc -l
ls -1t "$PHASE/runs" 2>/dev/null | head -5
echo "--- 日志末尾 ---"
tail -8 "$PHASE/logs/run_all_$(date +%Y%m%d).log" 2>/dev/null || echo "(无今日日志)"
