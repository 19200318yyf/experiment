#!/usr/bin/env bash
# 后台串行跑 Towards VLM 队列
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
QUEUE="${1:?用法: launch_background.sh <queue.txt>}"
LOG="${SCRIPT_DIR}/../logs/background_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$(dirname "$LOG")"
nohup bash "${SCRIPT_DIR}/run_queue.sh" "$QUEUE" >"$LOG" 2>&1 &
echo $! > "${SCRIPT_DIR}/../logs/background.pid"
echo "已启动后台任务 PID=$(cat "${SCRIPT_DIR}/../logs/background.pid") 日志=$LOG"
