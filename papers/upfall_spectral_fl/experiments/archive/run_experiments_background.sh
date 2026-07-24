#!/usr/bin/env bash
# 仅跑实验阶段（数据已就绪时）
set -euo pipefail
WS="$(cd "$(dirname "$0")/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
LOG_DIR="$WS/experiments/archive"
MAIN_LOG="$LOG_DIR/run_experiments_background.log"
echo $$ > "$LOG_DIR/run_experiments_background.pid"
exec > >(tee -a "$MAIN_LOG") 2>&1

echo "[$(date '+%F %T')] 实验阶段后台启动 PID=$$"
cd "$FLFD_ROOT" && source .venv/bin/activate
export PYTHONPATH="$WS/code/tools"

python "$WS/code/tools/verify_protocol.py" --check-final-load

bash "$WS/experiments/phase0_protocol/scripts/run_smoke.sh"
bash "$WS/experiments/phase1a_baseline/scripts/run_batch.sh"
bash "$WS/experiments/phase3_fusion_models/scripts/run_screen.sh"
bash "$WS/experiments/phase1a_baseline/scripts/run_scaffold.sh"

echo "[$(date '+%F %T')] 实验阶段全部完成"
