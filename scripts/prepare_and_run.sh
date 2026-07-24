#!/usr/bin/env bash
# End-to-end pipeline: check data -> preprocess -> build clients -> background train
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

VENV_PY="$ROOT/.venv/bin/python"
TASK="${1:-multiclass}"
MODE="${2:-TS+C1}"
RUNS="${3:-10}"

if [[ ! -x "$VENV_PY" ]]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
fi

echo "=== Step 1: Dataset check ==="
$VENV_PY scripts/download_upfall.py --check || true
STATUS=$($VENV_PY scripts/download_upfall.py --check 2>/dev/null | grep -o "ready': True" || true)
if [[ -z "$STATUS" ]]; then
  echo "Real dataset not found. Generating synthetic data for pipeline validation..."
  $VENV_PY scripts/download_upfall.py --generate-synthetic
fi

echo "=== Step 2: Preprocess ==="
$VENV_PY data_processing.py --mode all

echo "=== Step 3: Build client datasets ==="
$VENV_PY build_client_data.py --mode all

echo "=== Step 4: Launch background training ($TASK / $MODE / $RUNS runs) ==="
bash scripts/run_background.sh "$TASK" "$MODE" "$RUNS"
bash scripts/status.sh
