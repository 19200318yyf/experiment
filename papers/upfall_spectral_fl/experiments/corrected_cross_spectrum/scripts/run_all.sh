#!/usr/bin/env bash
# 18 runs · 单进程串行 · 仅本项目目录
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG="$PHASE/logs/run_all_$(date +%Y%m%d).log"
mkdir -p "$PHASE/logs" "$PHASE/pids" "$PHASE/runs"
exec >> "$LOG" 2>&1

echo "[$(date '+%F %T')] ========== 修正 q_cv 补实验（串行 18 runs）=========="
echo "工作目录: $PHASE"
echo "profile: dev=r50lin_qcvnorm_v2fp | test=r50lin_qcvnorm_finalv2"

# held-out 前确保 final_v2 数据存在（仅读/写本项目 data，不碰其他目录）
if [[ -x "$PHASE/../phase8_supplement/scripts/build_final_v2_data.sh" ]]; then
  echo "[$(date '+%F %T')] 检查 final_v2 协议数据..."
  bash "$PHASE/../phase8_supplement/scripts/build_final_v2_data.sh" || true
fi

bash "$SCRIPT_DIR/run_queue.sh" "$PHASE/jobs/queue_all.txt"

echo "[$(date '+%F %T')] ========== 全部 18 runs 结束 =========="
