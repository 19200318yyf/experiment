#!/usr/bin/env bash
# P0/P1/P2 线性 probe × seed 42/43/44
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools:$WS/code/proposed"

echo "=== 跨谱线性 probe（3 seeds）==="
$VENV "$WS/code/tools/run_spectral_probe.py" --seeds 42 43 44
