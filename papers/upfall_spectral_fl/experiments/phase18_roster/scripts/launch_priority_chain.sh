#!/usr/bin/env bash
# Sequential priority train: remaining E3, then Phase18 B2+B1.
# Only occupies GPUs with used memory <= 100 MiB. Does not kill other processes.
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P18="$(cd "$SCRIPT_DIR/.." && pwd)"
P17="$(cd "$P18/../phase17_supplement_200" && pwd)"
REPO_ROOT="$(cd "$P18/../../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$P18/logs" "$P18/state" "$P18/runs" "$P18/analysis" "$P18/jobs" "$P18/checkpoints"
cd "$REPO_ROOT"

echo "===== $(date -Is) build Phase18 queues ====="
"$PYTHON" "$SCRIPT_DIR/build_phase18_queues.py"

echo "===== $(date -Is) Phase17 E3 remaining ====="
"$PYTHON" "$P17/scripts/phase17_pool.py" --queue "$P17/jobs/queue_e3_remaining9.txt"
"$PYTHON" "$P17/scripts/aggregate_e3.py"

echo "===== $(date -Is) Phase18 B2 then B1 ====="
"$PYTHON" "$SCRIPT_DIR/phase18_pool.py" --queue "$P18/jobs/queue_priority.txt"
"$PYTHON" "$SCRIPT_DIR/aggregate_phase18.py"

echo "===== $(date -Is) priority chain finished ====="
