#!/usr/bin/env bash
# 修复 Mask 旁路后的 A4-I-L-MD：仅 FedAvg × seed 42/43/44
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_a4il_md_v2"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

echo "=== A4-I-L-MD v2（Mask 修复）FedAvg 训练 ==="
for seed in "${SEEDS[@]}"; do
  echo "[$(date '+%H:%M:%S')] A4ILMD fedavg seed=$seed"
  $VENV "$WS/code/proposed/run.py" \
    --phase "$PHASE" \
    --protocol dev \
    --variant A4ILMD \
    --algorithm fedavg \
    --seed "$seed" \
    --rounds "$ROUNDS" \
    --batch-size 4 \
    --local-epochs 3 \
    --quiet
done

echo "=== robust checkpoint 缺失评估 ==="
$VENV "$WS/code/tools/run_video_missing_eval.py" \
  --phase-ckpt "$PHASE" \
  --phase-eval phase3_video_missing_a4il_md_v2_robust \
  --ckpt-type robust \
  --variants A4ILMD \
  --algorithm fedavg

echo "=== 对比汇总 ==="
$VENV "$WS/code/tools/summarize_a4il_vs_a1limd.py" --a4-phase phase3_video_missing_a4il_md_v2_robust
