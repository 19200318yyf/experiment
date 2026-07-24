#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE5="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE5/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
cd "$FLFD_ROOT"
echo "[$(date '+%F %T')] TinyCFL 前端预训练开始"
"$VENV" "$WS/code/baselines/tinycfl/pretrain_frontend.py" \
  --task binary --seed 42 --epochs 40
echo "[$(date '+%F %T')] 完成，checkpoint 位于 $PHASE5/checkpoints/tinycfl_frontend/"
