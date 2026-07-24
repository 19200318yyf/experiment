#!/usr/bin/env bash
# 全流程后台编排：数据准备 → 验收 → Phase0 → Phase1A → Phase3 → Phase1B
set -euo pipefail

WS="$(cd "$(dirname "$0")/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
LOG_DIR="$WS/experiments/archive"
mkdir -p "$LOG_DIR"

MAIN_LOG="$LOG_DIR/run_all_background.log"
PID_FILE="$LOG_DIR/run_all_background.pid"
echo $$ > "$PID_FILE"

exec > >(tee -a "$MAIN_LOG") 2>&1

echo "=========================================="
echo "[$(date '+%F %T')] 全流程后台任务启动 PID=$$"
echo "工作区: $WS"
echo "=========================================="

cd "$FLFD_ROOT"
source .venv/bin/activate
export PYTHONPATH="$WS/code/tools"

run_step() {
  local name="$1"
  shift
  echo ""
  echo "[$(date '+%F %T')] >>> $name"
  "$@"
  echo "[$(date '+%F %T')] <<< $name 完成"
}

# --- 1. 数据准备（若特征已存在则跳过提取）---
FEATURE_PKL="$WS/data/features/camera_mobilenet_v2/camera_features.pkl"
if [[ ! -f "$FEATURE_PKL" ]]; then
  run_step "提取 Camera MobileNet 特征" \
    python "$WS/code/tools/extract_camera_features.py"
else
  echo "[$(date '+%F %T')] 跳过特征提取（已存在）"
fi

if [[ ! -f "$WS/data/protocol_dev_v1/proposed/train.pkl" ]]; then
  run_step "构建 Proposed 数据" \
    python "$WS/code/tools/build_proposed_data.py" --protocol all
else
  echo "[$(date '+%F %T')] 跳过 Proposed 数据构建（已存在）"
fi

run_step "协议验收" \
  python "$WS/code/tools/verify_protocol.py" --check-final-load

# --- 2. Phase0 冒烟 ---
run_step "Phase0 Centralized+FedAvg" \
  bash "$WS/experiments/phase0_protocol/scripts/run_smoke.sh"

# --- 3. Phase1A 基线 + 多模态 ---
run_step "Phase1A 基线批跑" \
  bash "$WS/experiments/phase1a_baseline/scripts/run_batch.sh"

# --- 4. Phase3 A0-A3 筛选 ---
run_step "Phase3 融合模型筛选" \
  bash "$WS/experiments/phase3_fusion_models/scripts/run_screen.sh"

# --- 5. Phase1B SCAFFOLD（延后基线）---
run_step "Phase1B SCAFFOLD" \
  bash "$WS/experiments/phase1a_baseline/scripts/run_scaffold.sh"

echo ""
echo "=========================================="
echo "[$(date '+%F %T')] 全流程后台任务全部完成"
echo "主日志: $MAIN_LOG"
echo "=========================================="
