#!/usr/bin/env bash
# Phase0：1 seed 冒烟 — Centralized + FedAvg，dev 协议，Trial3 不评
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="$FLFD_ROOT/.venv/bin/python"
export PYTHONPATH="$WS/code/tools"

ROUNDS="${ROUNDS:-30}"
BATCH="${BATCH:-4}"
SEED="${SEED:-42}"

run_one() {
  local algo="$1"
  echo ">>> FL-FD $algo seed=$SEED rounds=$ROUNDS batch=$BATCH"
  $VENV "$WS/code/flfd/run.py" \
    --phase phase0_protocol \
    --protocol dev \
    --algorithm "$algo" \
    --input-mode TS+C1 \
    --seed "$SEED" \
    --rounds "$ROUNDS" \
    --batch-size "$BATCH" \
    --local-epochs 3
}

run_one centralized
run_one fedavg

echo "Phase0 冒烟完成"
