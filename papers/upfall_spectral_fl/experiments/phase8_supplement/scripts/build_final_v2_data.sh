#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE8="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE8/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"

echo "[$(date '+%F %T')] 构建 final_v2 数据..."
"$VENV" "$WS/code/tools/build_flfd_data_v2.py" --protocol final_v2 --mode TS+C1
"$VENV" "$WS/code/tools/build_skeleton_proposed_data_v2.py"
