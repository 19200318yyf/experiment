#!/usr/bin/env bash
# D2：A3-v4 Centralized seed=42 单种子诊断
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

echo "=== D2: A3-v4 Centralized seed=42 ==="
$VENV "$WS/code/proposed/run.py" \
  --phase phase3_diagnostic_d2 \
  --protocol dev \
  --variant A3 \
  --algorithm centralized \
  --seed 42 \
  --rounds 50 \
  --batch-size 4 \
  --local-epochs 3

echo "=== D2 完成 ==="
