#!/usr/bin/env bash
# 续跑 Phase3 + Phase1B（Phase0/1A 已完成时）
set -euo pipefail
WS="$(cd "$(dirname "$0")/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
LOG_DIR="$WS/experiments/archive"
MAIN_LOG="$LOG_DIR/run_phase3_phase1b.log"
echo $$ > "$LOG_DIR/run_phase3_phase1b.pid"
exec > >(tee -a "$MAIN_LOG") 2>&1

echo "[$(date '+%F %T')] Phase3+Phase1B 后台启动 PID=$$"
cd "$FLFD_ROOT" && source .venv/bin/activate
export PYTHONPATH="$WS/code/tools"

bash "$WS/experiments/phase3_fusion_models/scripts/run_screen.sh"
bash "$WS/experiments/phase1a_baseline/scripts/run_scaffold.sh"

echo "[$(date '+%F %T')] Phase3+Phase1B 全部完成"
