#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PHASE_DIR/../../../.." && pwd)"
PROFILE="recommended"
GPUS="auto"
WORKERS=1
FAIL_FAST=0
RESUME=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo-root) REPO_ROOT="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --gpus) GPUS="$2"; shift 2 ;;
    --workers-per-gpu) WORKERS="$2"; shift 2 ;;
    --fail-fast) FAIL_FAST=1; shift ;;
    --resume) RESUME=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "python not found: $PYTHON (set PYTHON=... or create $REPO_ROOT/.venv)" >&2
  exit 1
fi

cd "$REPO_ROOT"
"$PYTHON" "$SCRIPT_DIR/preflight_phase11.py" --require-data --write-manifests
"$PYTHON" "$SCRIPT_DIR/build_phase11_queues.py"

case "$PROFILE" in
  minimum|recommended|full) ;;
  *) echo "profile must be minimum, recommended, or full" >&2; exit 2 ;;
esac

queues=("$PHASE_DIR/jobs/queue_e1_participating.txt" "$PHASE_DIR/jobs/queue_e2_strict_heldout.txt")
if [[ "$PROFILE" != "minimum" ]]; then
  queues+=("$PHASE_DIR/jobs/queue_e4_ablation.txt" "$PHASE_DIR/jobs/queue_e5_sensitivity.txt")
fi

args=(--gpus "$GPUS" --workers-per-gpu "$WORKERS")
[[ "$FAIL_FAST" == 1 ]] && args+=(--fail-fast)
[[ "$RESUME" == 1 ]] && args+=(--resume)
for queue in "${queues[@]}"; do args+=(--queue "$queue"); done
"$PYTHON" "$SCRIPT_DIR/phase11_scheduler.py" "${args[@]}"

"$PYTHON" "$SCRIPT_DIR/run_robustness_for_completed.py" --require-complete
"$PYTHON" "$SCRIPT_DIR/validate_run_artifacts.py" --require-complete
"$PYTHON" "$SCRIPT_DIR/summarize_phase11.py" --require-results
echo "Phase11 profile $PROFILE completed"
