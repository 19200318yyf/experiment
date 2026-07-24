#!/usr/bin/env bash
# 解压 upfall Camera1 -> 预处理 -> 构建客户端数据 -> 后台训练（multiclass TS+C1）
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VENV_PY="$ROOT/.venv/bin/python"
mkdir -p logs outputs

STAMP="$(date +%Y%m%d_%H%M%S)"
MASTER_LOG="logs/unzip_and_reproduce_${STAMP}.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER_LOG"
}

log "========== 阶段 1/4: 解压 Camera1.zip（解压后删除 zip）=========="
"$VENV_PY" scripts/unzip_upfall_camera1.py --log-file logs/unzip_camera1.log 2>&1 | tee -a "$MASTER_LOG"

CAMERA_COUNT=$(find "$ROOT/dataset/camera" -type f \( -name '*.png' -o -name '*.jpg' \) 2>/dev/null | wc -l)
log "解压后 camera 目录图片总数: $CAMERA_COUNT"

if [[ "$CAMERA_COUNT" -lt 1000 ]]; then
  log "错误: camera 图片数量过少，中止后续流程"
  exit 1
fi

log "========== 阶段 2/4: 数据预处理（TS+C1 / C1 / TS）=========="
for MODE in TS+C1 C1 TS; do
  log "预处理模式: $MODE"
  "$VENV_PY" data_processing.py --mode "$MODE" --camera-source frames 2>&1 | tee -a "$MASTER_LOG"
done

log "========== 阶段 3/4: 构建联邦学习客户端数据 =========="
for MODE in TS+C1 C1 TS; do
  log "构建客户端: $MODE"
  "$VENV_PY" build_client_data.py --mode "$MODE" 2>&1 | tee -a "$MASTER_LOG"
done

log "========== 阶段 4/4: 启动实验 multiclass TS+C1（10 次运行）=========="
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
EXP_LOG="logs/multiclass_TS+C1_${STAMP}.log"
nohup "$VENV_PY" run_experiment.py --task multiclass --mode TS+C1 --runs 10 \
  > "$EXP_LOG" 2>&1 &
echo $! > logs/multiclass_TS+C1.pid
log "实验已在后台启动，PID=$(cat logs/multiclass_TS+C1.pid)，日志: $EXP_LOG"
log "========== 流水线完成（训练仍在后台运行）=========="
