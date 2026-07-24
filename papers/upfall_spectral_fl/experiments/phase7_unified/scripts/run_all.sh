#!/usr/bin/env bash
# Phase7 UPU 全量队列：主表 → TCNTE → FL-FD → 汇总写回实验总结
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE7="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE7/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
LOG_DIR="$PHASE7/logs"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/run_all_$(date +%Y%m%d).log"

exec >> "$MASTER_LOG" 2>&1
echo "[$(date '+%F %T')] ========== Phase7 UPU 全量实验开始 =========="

bash "$SCRIPT_DIR/run_queue.sh" "$PHASE7/jobs/queue_main.txt"
bash "$SCRIPT_DIR/run_queue.sh" "$PHASE7/jobs/queue_tcnte.txt"
bash "$SCRIPT_DIR/run_queue_flfd.sh" "$PHASE7/jobs/queue_flfd.txt"

VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
echo "[$(date '+%F %T')] >>> 汇总 phase7 结果"
"$VENV" "$PHASE7/scripts/summarize_phase7.py"
"$VENV" "$PHASE7/scripts/update_experiment_summary.py"

echo "[$(date '+%F %T')] ========== Phase7 UPU 全量实验结束 =========="
