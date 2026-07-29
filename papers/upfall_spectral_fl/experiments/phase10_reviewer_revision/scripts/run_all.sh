#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
LOG="$PHASE/logs/run_all_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$PHASE/logs" "$PHASE/pids" "$PHASE/runs" "$PHASE/generated"
exec >>"$LOG" 2>&1

echo "[$(date '+%F %T')] Phase 10 started"
echo "repo=$REPO git=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
echo "python=$PYTHON cuda=${CUDA_VISIBLE_DEVICES:-0}"

bash "$SCRIPT_DIR/prepare_protocols.sh"
bash "$SCRIPT_DIR/preflight.sh" --require-data
bash "$SCRIPT_DIR/run_queue.sh" "$PHASE/jobs/01_participating.tsv"
bash "$SCRIPT_DIR/run_adapted_baselines.sh"
bash "$SCRIPT_DIR/run_queue.sh" "$PHASE/jobs/02_subject_heldout.tsv"
bash "$SCRIPT_DIR/run_personalization_queue.sh"
bash "$SCRIPT_DIR/run_queue.sh" "$PHASE/jobs/03_spectral_sensitivity.tsv"
"$PYTHON" "$SCRIPT_DIR/run_robustness_pending.py"
"$PYTHON" "$SCRIPT_DIR/generate_artifacts.py"

echo "[$(date '+%F %T')] Phase 10 completed"
