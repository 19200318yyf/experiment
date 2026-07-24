#!/usr/bin/env bash
PHASE5="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$PHASE5/pids/phase5_background.pid"
if [[ ! -f "$PID_FILE" ]]; then
  echo "无 PID 文件"
  exit 0
fi
PID=$(cat "$PID_FILE")
if ! kill -0 "$PID" 2>/dev/null; then
  echo "进程已结束，清理 PID"
  rm -f "$PID_FILE"
  exit 0
fi
echo "发送 SIGTERM 到 $PID"
kill -TERM "$PID" 2>/dev/null || true
for i in $(seq 1 30); do
  kill -0 "$PID" 2>/dev/null || { rm -f "$PID_FILE"; echo "已停止"; exit 0; }
  sleep 1
done
echo "强制 SIGKILL"
kill -KILL "$PID" 2>/dev/null || true
rm -f "$PID_FILE"
