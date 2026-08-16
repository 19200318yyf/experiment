#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
DATA_ROOT="$WORKSPACE/data/flfd_gasf"
OLD_DATA="$WORKSPACE/data/protocol_dev_v2_fallpos/flfd/TS+C1"

export PYTHONPATH="$WORKSPACE/code/tools:$WORKSPACE/code:$WORKSPACE/code/flfd"

echo "[$(date '+%F %T')] keep old GADF at $OLD_DATA"
if [[ ! -s "$OLD_DATA/train.pkl" ]]; then
  echo "warning: old GADF train.pkl not found, continuing"
fi

echo "[$(date '+%F %T')] generate GASF data -> $DATA_ROOT"
"$PYTHON" "$WORKSPACE/code/tools/build_flfd_data_v2.py" \
  --protocol dev_v2 \
  --mode TS+C1 \
  --output-dir "$DATA_ROOT"

"$PYTHON" "$SCRIPT_DIR/verify_gasf.py" --pkl "$DATA_ROOT/protocol_dev_v2_fallpos/flfd/TS+C1/train.pkl"
"$PYTHON" "$SCRIPT_DIR/verify_gasf.py" --pkl "$DATA_ROOT/protocol_dev_v2_fallpos/flfd/TS+C1/val.pkl"

bash "$SCRIPT_DIR/run_flfd_5seed.sh"
