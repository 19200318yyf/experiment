#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$SCRIPT_DIR/validate_run_artifacts.py" --require-complete
python3 "$SCRIPT_DIR/summarize_phase11.py" --require-results
