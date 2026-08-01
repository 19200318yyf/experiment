#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
QUEUE="$PHASE/jobs_adam_aligned/04_flfd_metrics.tsv"
RUNS="$PHASE/runs_adam_aligned/adapted/flfd"

mkdir -p "$RUNS"
export PYTHONPATH="$WORKSPACE/code:$WORKSPACE/code/tools:$WORKSPACE/code/baselines:$WORKSPACE/code/proposed:$WORKSPACE/code/flfd"

while IFS=$'\t' read -r TASK SEED || [[ -n "${TASK:-}" ]]; do
  [[ -z "${TASK:-}" || "$TASK" == \#* ]] && continue
  if "$PYTHON" "$SCRIPT_DIR/check_adapted_completed.py" \
      --runs "$RUNS" --method flfd_ts_c1 --task "$TASK" --seed "$SEED" >/dev/null 2>&1; then
    echo "FL-FD metrics complete; skipped: task=$TASK seed=$SEED"
    continue
  fi
  OUT="$RUNS/phase10_flfd_ts_c1_${TASK}_s${SEED}"
  echo "[$(date '+%F %T')] FL-FD metrics: task=$TASK seed=$SEED"
  "$PYTHON" "$WORKSPACE/code/flfd/run.py" \
    --phase phase10_reviewer_revision --protocol dev_v2 --task "$TASK" \
    --input-mode TS+C1 --algorithm fedavg --seed "$SEED" --rounds 50 \
    --batch-size 4 --local-epochs 3 --clients-per-round 12 --lr 0.001 \
    --momentum 0.0001 --output-dir "$OUT" --quiet
done < "$QUEUE"
