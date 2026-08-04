#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
RUNS="$PHASE/runs_adam_aligned"
OUTPUT="$PHASE/generated_adam_aligned/supplemental"
LOG="$PHASE/logs/supplemental_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$PHASE/logs" "$PHASE/pids" "$OUTPUT"
exec >>"$LOG" 2>&1

echo "[$(date '+%F %T')] supplemental evaluation started"
echo "repo=$REPO git=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "python=$PYTHON cuda=${CUDA_VISIBLE_DEVICES:-0}"

bash "$SCRIPT_DIR/preflight_adam_aligned.sh" --require-data

# Fast post-hoc analysis from the 30 recorded binary prediction sets.
"$PYTHON" "$SCRIPT_DIR/analyze_fall_detection_predictions.py" \
  --runs "$RUNS" \
  --scope all \
  --output-dir "$OUTPUT/clinical" \
  --require-complete

# Participating-client robustness is retained for continuity with Phase 10.
"$PYTHON" "$SCRIPT_DIR/run_robustness_pending.py" \
  --runs "$RUNS" \
  --scope participating \
  --run-profile phase10_adam_aligned_participating_v1 \
  --output-dir "$OUTPUT/participating_robustness"
"$PYTHON" "$SCRIPT_DIR/aggregate_robustness_results.py" \
  --input-root "$OUTPUT/participating_robustness" \
  --output-dir "$OUTPUT/participating_robustness_summary" \
  --scope participating \
  --require-complete

# New experiment: all 5 folds x 5 seeds of the strict unseen-subject protocol.
"$PYTHON" "$SCRIPT_DIR/run_robustness_pending.py" \
  --runs "$RUNS" \
  --scope strict \
  --output-dir "$OUTPUT/strict_robustness"
"$PYTHON" "$SCRIPT_DIR/aggregate_robustness_results.py" \
  --input-root "$OUTPUT/strict_robustness" \
  --output-dir "$OUTPUT/strict_robustness_summary" \
  --scope strict \
  --require-complete

"$PYTHON" "$SCRIPT_DIR/plot_supplemental_results.py" \
  --supplemental-root "$OUTPUT" \
  --output-dir "$OUTPUT/figures"

echo "[$(date '+%F %T')] supplemental evaluation completed"
