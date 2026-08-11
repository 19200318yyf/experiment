#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
"$PYTHON" papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/preflight_phase11.py --require-data --write-manifests
"$PYTHON" papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/validate_run_artifacts.py
