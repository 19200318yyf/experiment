#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
"$PYTHON" "$SCRIPT_DIR/validate_run_artifacts.py" --require-complete
"$PYTHON" "$SCRIPT_DIR/summarize_phase11.py" --require-results
