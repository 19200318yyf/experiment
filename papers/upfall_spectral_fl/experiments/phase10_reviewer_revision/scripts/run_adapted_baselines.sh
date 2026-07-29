#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
QUEUE="$PHASE/jobs/05_adapted_baselines.tsv"
RUNS="$PHASE/runs/adapted"
FRONTEND="$WORKSPACE/experiments/phase5_baselines/checkpoints/tinycfl_frontend"
mkdir -p "$RUNS/flfd" "$RUNS/tinycfl"
export PYTHONPATH="$WORKSPACE/code:$WORKSPACE/code/tools:$WORKSPACE/code/baselines:$WORKSPACE/code/proposed:$WORKSPACE/code/flfd"

while IFS=$'\t' read -r METHOD TASK SEED || [[ -n "${METHOD:-}" ]]; do
  [[ -z "${METHOD:-}" || "$METHOD" == \#* ]] && continue
  if "$PYTHON" "$SCRIPT_DIR/check_adapted_completed.py" \
      --runs "$RUNS" --method "$METHOD" --task "$TASK" --seed "$SEED" >/dev/null 2>&1; then
    echo "adapted baseline complete; skipped: method=$METHOD task=$TASK seed=$SEED"
    continue
  fi
  if [[ "$METHOD" == "tinycfl_full" ]]; then
    "$PYTHON" "$WORKSPACE/code/baselines/run_phase5.py" \
      --method tinycfl_full --eval-protocol participating --task "$TASK" --seed "$SEED" \
      --rounds 50 --batch-size 4 --local-epochs 3 --lr 0.001 --optimizer adam \
      --primary-metric accuracy --run-profile phase10_participating_v1 \
      --frontend-ckpt-dir "$FRONTEND" --output-dir "$RUNS/tinycfl" --quiet
  else
    OUT="$RUNS/flfd/phase10_flfd_ts_c1_${TASK}_s${SEED}"
    "$PYTHON" "$WORKSPACE/code/flfd/run.py" \
      --phase phase10_reviewer_revision --protocol dev_v2 --task "$TASK" \
      --input-mode TS+C1 --algorithm fedavg --seed "$SEED" --rounds 50 \
      --batch-size 4 --local-epochs 3 --clients-per-round 12 --lr 0.001 \
      --momentum 0.0001 --output-dir "$OUT" --quiet
  fi
done < "$QUEUE"
