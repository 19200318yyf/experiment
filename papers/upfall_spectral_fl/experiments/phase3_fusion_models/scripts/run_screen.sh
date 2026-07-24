#!/usr/bin/env bash
# Phase3：A0–A3 融合筛选，先 1 seed 再 3 seeds
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="$FLFD_ROOT/.venv/bin/python"
export PYTHONPATH="$WS/code/tools"

ROUNDS="${ROUNDS:-50}"
VARIANTS=(A0 A1 A2 A3)

run_variant() {
  local variant="$1" seed="$2"
  $VENV "$WS/code/proposed/run.py" \
    --phase phase3_fusion_models \
    --protocol dev \
    --variant "$variant" \
    --algorithm fedavg \
    --seed "$seed" \
    --rounds "$ROUNDS" \
    --batch-size 4 \
    --local-epochs 3
}

for v in "${VARIANTS[@]}"; do
  run_variant "$v" 42
done

for seed in 42 43 44; do
  for v in "${VARIANTS[@]}"; do
    run_variant "$v" "$seed"
  done
done

echo "Phase3 筛选完成"
