#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
LOG="$PHASE/logs/adam_aligned_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$PHASE/logs" "$PHASE/pids" "$PHASE/runs_adam_aligned" "$PHASE/generated_adam_aligned"
exec >>"$LOG" 2>&1

echo "[$(date '+%F %T')] Adam-aligned Phase 10 rerun started"
echo "repo=$REPO git=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "python=$PYTHON cuda=${CUDA_VISIBLE_DEVICES:-0}"

bash "$SCRIPT_DIR/preflight_adam_aligned.sh" --require-data
bash "$SCRIPT_DIR/run_adam_aligned_queue.sh" "$PHASE/jobs_adam_aligned/01_participating.tsv"
bash "$SCRIPT_DIR/run_adam_aligned_queue.sh" "$PHASE/jobs_adam_aligned/02_subject_heldout.tsv"
bash "$SCRIPT_DIR/run_adam_aligned_queue.sh" "$PHASE/jobs_adam_aligned/03_spectral_sensitivity.tsv"
bash "$SCRIPT_DIR/run_flfd_metrics_queue.sh"
"$PYTHON" "$SCRIPT_DIR/run_robustness_pending.py" \
  --runs "$PHASE/runs_adam_aligned" \
  --run-profile phase10_adam_aligned_participating_v1 \
  --output-dir "$PHASE/generated_adam_aligned/robustness"
"$PYTHON" "$SCRIPT_DIR/generate_adam_aligned_artifacts.py"

echo "[$(date '+%F %T')] Adam-aligned Phase 10 rerun completed"
