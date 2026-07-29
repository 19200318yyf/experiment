#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
export PYTHONPATH="$WORKSPACE/code:$WORKSPACE/code/tools:$WORKSPACE/code/baselines:$WORKSPACE/code/proposed:$REPO"

"$PYTHON" "$SCRIPT_DIR/generate_jobs.py"
"$PYTHON" "$SCRIPT_DIR/preflight.py" "$@"
"$PYTHON" -m unittest papers.upfall_spectral_fl.experiments.phase10_reviewer_revision.tests.test_revision_utilities
for script in "$SCRIPT_DIR"/*.sh; do
  bash -n "$script"
done
"$PYTHON" -c 'import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())'
echo "Phase 10 preflight passed"

