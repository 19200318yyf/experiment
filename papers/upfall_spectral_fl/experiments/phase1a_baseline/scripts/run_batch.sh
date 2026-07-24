#!/usr/bin/env bash
# Phase1A：3 seeds 基线 + 多模态 + B/E 扫描
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="$FLFD_ROOT/.venv/bin/python"
export PYTHONPATH="$WS/code/tools"

ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

prepare_modes() {
  for mode in TS C1 TS+C1; do
    $VENV "$WS/code/tools/build_flfd_data.py" --protocol dev --mode "$mode"
  done
}

run_baseline() {
  local algo="$1" batch="$2" epochs="$3" seed="$4" mode="${5:-TS+C1}"
  $VENV "$WS/code/flfd/run.py" \
    --phase phase1a_baseline \
    --protocol dev \
    --algorithm "$algo" \
    --input-mode "$mode" \
    --seed "$seed" \
    --rounds "$ROUNDS" \
    --batch-size "$batch" \
    --local-epochs "$epochs"
}

prepare_modes

for seed in "${SEEDS[@]}"; do
  for batch in 4 8; do
    for epochs in 3 5; do
      run_baseline centralized "$batch" "$epochs" "$seed" TS+C1
      run_baseline fedavg "$batch" "$epochs" "$seed" TS+C1
      run_baseline fedprox "$batch" "$epochs" "$seed" TS+C1
    done
  done
done

for seed in "${SEEDS[@]}"; do
  for mode in TS C1 TS+C1; do
    run_baseline fedavg 4 3 "$seed" "$mode"
  done
done

echo "Phase1A 批跑完成"
