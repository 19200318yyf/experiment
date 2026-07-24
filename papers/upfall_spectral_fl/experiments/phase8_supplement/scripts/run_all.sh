#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE8="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG="$PHASE8/logs/run_all_$(date +%Y%m%d).log"
mkdir -p "$PHASE8/logs" "$PHASE8/pids" "$PHASE8/runs"
exec >> "$LOG" 2>&1

echo "[$(date '+%F %T')] ========== Phase8 补实验开始 =========="
bash "$SCRIPT_DIR/build_final_v2_data.sh"
bash "$SCRIPT_DIR/run_queue.sh" "$PHASE8/jobs/queue_robustness.txt"
EVAL_PROTOCOL=final_v2 RUN_PROFILE=r50lin_finalv2 bash "$SCRIPT_DIR/run_queue.sh" "$PHASE8/jobs/queue_final_v2.txt"
bash "$SCRIPT_DIR/run_queue_flfd_final.sh" "$PHASE8/jobs/queue_flfd_final.txt"
echo "[$(date '+%F %T')] ========== Phase8 补实验结束 =========="
