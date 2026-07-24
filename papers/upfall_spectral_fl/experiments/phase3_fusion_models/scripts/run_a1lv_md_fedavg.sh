#!/usr/bin/env bash
# A1L-V-MD：视频主导 + Modality Dropout，FedAvg × seed 42/43/44
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

PHASE="phase3_a1lv_md"
ROUNDS="${ROUNDS:-50}"
SEEDS=(42 43 44)

echo "=== A1L-V-MD FedAvg 训练 ==="
for seed in "${SEEDS[@]}"; do
  echo "[$(date '+%H:%M:%S')] A1LMD fedavg seed=$seed"
  $VENV "$WS/code/proposed/run.py" \
    --phase "$PHASE" \
    --protocol dev \
    --variant A1LMD \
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
  --phase-eval phase3_video_missing_a1lv_md_robust \
  --ckpt-type robust \
  --variants A1LMD \
  --algorithm fedavg

echo "=== 对比汇总 ==="
$VENV "$WS/code/tools/summarize_a1lvmd_vs_a1limd.py" \
  --a1lv-phase phase3_video_missing_a1lv_md_robust
