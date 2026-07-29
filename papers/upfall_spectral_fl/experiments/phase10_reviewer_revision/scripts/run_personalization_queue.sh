#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
QUEUE="$PHASE/jobs/04_personalization.tsv"
RUNS="$PHASE/runs"
export PYTHONPATH="$WORKSPACE/code:$WORKSPACE/code/tools:$WORKSPACE/code/baselines:$WORKSPACE/code/proposed:$REPO"

while IFS=$'\t' read -r METHOD TASK SEED FOLD PROFILE || [[ -n "${METHOD:-}" ]]; do
  [[ -z "${METHOD:-}" || "$METHOD" == \#* ]] && continue
  if "$PYTHON" "$SCRIPT_DIR/check_personalization_completed.py" \
      --runs "$RUNS" --task "$TASK" --seed "$SEED" --fold "$FOLD" >/dev/null 2>&1; then
    echo "personalization complete; skipped: task=$TASK seed=$SEED fold=$FOLD"
    continue
  fi
  "$PYTHON" "$WORKSPACE/code/baselines/run_phase5.py" \
    --method fedper --task "$TASK" --eval-protocol heldout_b1 --fold "$FOLD" \
    --seed "$SEED" --rounds 50 --batch-size 4 --local-epochs 3 --lr 0.001 \
    --output-dir "$RUNS" --quiet
done < "$QUEUE"

