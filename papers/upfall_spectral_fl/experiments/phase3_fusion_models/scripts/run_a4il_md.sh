#!/usr/bin/env bash
# A4-I-L-MD：6 组训练 + robust checkpoint 缺失评估
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_a4il_md"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

echo "=== A4-I-L-MD 训练 p=0.3 ==="
for seed in "${SEEDS[@]}"; do
  for algo in centralized fedavg; do
    echo "[$(date '+%H:%M:%S')] A4ILMD $algo seed=$seed"
    $VENV "$WS/code/proposed/run.py" \
      --phase "$PHASE" \
      --protocol dev \
      --variant A4ILMD \
      --algorithm "$algo" \
      --seed "$seed" \
      --rounds "$ROUNDS" \
      --batch-size 4 \
      --local-epochs 3 \
      --quiet
  done
done

echo "=== A4ILMD robust 缺失评估 ==="
$VENV "$WS/code/tools/run_video_missing_eval.py" \
  --phase-ckpt phase3_a4il_md \
  --phase-eval phase3_video_missing_a4il_md_robust \
  --ckpt-type robust \
  --variants A4ILMD

echo "=== 对比汇总 ==="
$VENV "$WS/code/tools/summarize_a4il_vs_a1limd.py"
