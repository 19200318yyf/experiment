#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment is not executable: $PYTHON" >&2
  exit 2
fi

"$PYTHON" "$SCRIPT_DIR/generate_adam_aligned_jobs.py"
"$PYTHON" "$SCRIPT_DIR/preflight_adam_aligned.py" "$@"
bash -n "$SCRIPT_DIR/run_adam_aligned_queue.sh"
bash -n "$SCRIPT_DIR/run_adam_aligned_all.sh"
bash -n "$SCRIPT_DIR/run_flfd_metrics_queue.sh"
bash -n "$SCRIPT_DIR/launch_adam_aligned_background.sh"
bash -n "$SCRIPT_DIR/status_adam_aligned.sh"
bash -n "$SCRIPT_DIR/run_supplemental_all.sh"
bash -n "$SCRIPT_DIR/launch_supplemental_background.sh"
bash -n "$SCRIPT_DIR/status_supplemental.sh"
echo "Adam-aligned shell syntax ok"
