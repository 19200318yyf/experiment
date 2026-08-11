#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT="$(cd "$PHASE_DIR/../../../.." && pwd)"
cd "$ROOT"
nohup bash "$SCRIPT_DIR/run_phase11_all.sh" --repo-root "$ROOT" --profile recommended --gpus auto --workers-per-gpu 1 --fail-fast --resume \
  > "$PHASE_DIR/logs/master.out" 2>&1 &
echo $! > "$PHASE_DIR/state/master.pid"
echo "started pid=$!"
