#!/usr/bin/env bash
# A4 冒烟：Centralized + FedAvg seed=42
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_a4_smoke"
echo "=== A4 Frequency-Conditioned Gate 冒烟 seed=42 ==="
for algo in centralized fedavg; do
  echo "[$(date '+%H:%M:%S')] A4 $algo seed=42"
  $VENV "$WS/code/proposed/run.py" \
    --phase "$PHASE" \
    --protocol dev \
    --variant A4 \
    --algorithm "$algo" \
    --seed 42 \
    --rounds 50 \
    --batch-size 4 \
    --local-epochs 3
done
echo "=== A4 冒烟完成 ==="
