#!/usr/bin/env bash
# 骨架实验试点全流程（后台）：step1 提取 → step2 基线训练
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
LOG_DIR="$WS/experiments/skeleton_fusion/archive"
mkdir -p "$LOG_DIR"
MASTER_LOG="$LOG_DIR/pilot_pipeline_$(date '+%Y%m%d_%H%M%S').log"

exec > >(tee -a "$MASTER_LOG") 2>&1
echo "=== 骨架试点全流程开始 $(date) ==="
echo "主日志: $MASTER_LOG"

bash "$WS/experiments/skeleton_fusion/scripts/step1_extract_skeleton.sh"
echo "=== step1 完成 $(date)，开始 step2 基线 ==="
bash "$WS/experiments/skeleton_fusion/scripts/step2_baselines.sh"
echo "=== 骨架试点全流程完成 $(date) ==="
