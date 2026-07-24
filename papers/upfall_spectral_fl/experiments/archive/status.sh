#!/usr/bin/env bash
# 查看后台全流程进度
WS="$(cd "$(dirname "$0")/../.." && pwd)"
PID_FILE="$WS/experiments/archive/run_experiments_background.pid"
if [[ ! -f "$PID_FILE" ]]; then
  PID_FILE="$WS/experiments/archive/run_all_background.pid"
fi
MAIN_LOG="$WS/experiments/archive/run_experiments_background.log"
if [[ ! -f "$MAIN_LOG" ]]; then
  MAIN_LOG="$WS/experiments/archive/run_all_background.log"
fi
NOHUP_LOG="$WS/experiments/archive/nohup_all.log"

echo "=== UP-Fall 后台实验状态 ==="
if [[ -f "$PID_FILE" ]]; then
  PID=$(cat "$PID_FILE")
  if ps -p "$PID" > /dev/null 2>&1; then
    echo "状态: 运行中 (PID=$PID)"
  else
    echo "状态: 已结束 (PID=$PID)"
  fi
else
  echo "状态: 未找到 PID 文件"
fi

echo ""
echo "--- 最近日志 (run_all_background.log) ---"
tail -20 "$MAIN_LOG" 2>/dev/null || echo "(暂无)"

echo ""
echo "--- 数据产物 ---"
ls -la "$WS/data/protocol_dev_v1/flfd/TS+C1/" 2>/dev/null || true
ls -la "$WS/data/features/camera_mobilenet_v2/" 2>/dev/null || true
ls -la "$WS/data/protocol_dev_v1/proposed/" 2>/dev/null || true

echo ""
echo "--- 实验 runs 数量 ---"
find "$WS/experiments" -name result.json 2>/dev/null | wc -l | xargs echo "已完成 runs:"
