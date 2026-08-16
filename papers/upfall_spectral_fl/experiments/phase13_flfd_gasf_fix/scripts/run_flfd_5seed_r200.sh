#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
DATA_ROOT="$WORKSPACE/data/flfd_gasf"
RUNS="$PHASE/runs_r200"
LOGS="$PHASE/logs"
GPU="${FLFD_GPU:-5}"
ROUNDS=200

mkdir -p "$RUNS" "$LOGS"
export PYTHONPATH="$WORKSPACE/code:$WORKSPACE/code/tools:$WORKSPACE/code/baselines:$WORKSPACE/code/proposed:$WORKSPACE/code/flfd:$WORKSPACE/code/revision"
export CUDA_VISIBLE_DEVICES="$GPU"

echo "[$(date '+%F %T')] FL-FD GASF 200-round 5-seed start gpu=$GPU data_root=$DATA_ROOT"

for TASK in binary multiclass; do
  for SEED in 42 43 44 45 46; do
    OUT="$RUNS/flfd_gasf_r200_${TASK}_s${SEED}"
    if [[ -f "$OUT/result.json" ]]; then
      echo "[$(date '+%F %T')] skip existing $TASK seed=$SEED"
      continue
    fi
    echo "[$(date '+%F %T')] train $TASK seed=$SEED rounds=$ROUNDS"
    "$PYTHON" "$WORKSPACE/code/flfd/run.py" \
      --phase phase13_flfd_gasf_r200 \
      --protocol dev_v2 \
      --task "$TASK" \
      --input-mode TS+C1 \
      --algorithm fedavg \
      --seed "$SEED" \
      --rounds "$ROUNDS" \
      --batch-size 4 \
      --local-epochs 3 \
      --clients-per-round 12 \
      --lr 0.001 \
      --momentum 0.0001 \
      --data-root "$DATA_ROOT" \
      --output-dir "$OUT" \
      --quiet
    "$PYTHON" - <<PY
import json
from pathlib import Path
p = Path("$OUT") / "result.json"
result = json.loads(p.read_text(encoding="utf-8"))
best_round = result.get("best_round")
if best_round is None or int(best_round) <= 0:
    raise SystemExit(f"best_round must be > 0, got {best_round} in {p}")
print(
    f"ok best_round={best_round} selection={result.get('selection_metric')} "
    f"score={result.get('best_val_score')}"
)
PY
  done
done

echo "[$(date '+%F %T')] FL-FD GASF 200-round 5-seed done"
