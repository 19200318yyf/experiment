#!/usr/bin/env bash
# 诊断实验：官方共享模型 vs 标准 FedAvg+GroupNorm vs FedBN
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VENV_PY="$ROOT/.venv/bin/python"
PROCESSED="$ROOT/outputs/processed"
mkdir -p logs outputs

STAMP="$(date +%Y%m%d_%H%M%S)"
MASTER="logs/diagnostic_${STAMP}.log"

log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$MASTER"
}

run_exp() {
  local tag="$1"
  local fl_mode="$2"
  local norm="$3"
  local log_file="logs/multiclass_TS+C1_${tag}_${STAMP}.log"
  log ">>> 开始实验: tag=${tag} fl_mode=${fl_mode} norm=${norm}"
  "$VENV_PY" run_experiment.py \
    --task multiclass \
    --mode TS+C1 \
    --runs 10 \
    --fl-mode "$fl_mode" \
    --norm "$norm" \
    --metric-average weighted \
    --processed-dir "$PROCESSED" \
    --tag "$tag" \
    2>&1 | tee "$log_file"
  log "<<< 完成: ${tag}"
}

log "========== 诊断实验开始（使用 outputs/processed 已有数据）=========="
log "实验 1/3: 官方共享模型行为（预期 ~88-90%）"
run_exp "official_shared" "official" "batchnorm"

log "实验 2/3: 标准 FedAvg + GroupNorm"
run_exp "correct_groupnorm" "correct" "groupnorm"

log "实验 3/3: FedBN（不聚合 BN 统计量）"
run_exp "fedbn" "fedbn" "batchnorm"

log "========== 全部诊断实验完成 =========="
