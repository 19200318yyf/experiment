#!/usr/bin/env bash
# TinyCFL 11 类：预训练前端 + 后台队列（smoke + full×3 seeds）
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE5="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE5/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
cd "$FLFD_ROOT"

echo "[$(date '+%F %T')] 11 类前端预训练（multiclass, seed=42）"
"$VENV" "$WS/code/baselines/tinycfl/pretrain_frontend.py" \
  --task multiclass --seed 42 --epochs 40

echo "[$(date '+%F %T')] 启动 11 类 TinyCFL 后台队列"
bash "$SCRIPT_DIR/launch_background.sh" "$PHASE5/jobs/queue_tinycfl_multiclass.txt"
