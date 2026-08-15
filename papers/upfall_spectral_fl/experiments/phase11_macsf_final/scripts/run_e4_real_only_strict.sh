#!/usr/bin/env bash
# 仅实部交叉频谱：严格未见受试者 11 类，5 折 × 5 种子。不改 recommended 队列。
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PHASE_DIR/../../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
GPUS="${PHASE11_GPUS:-0}"
mkdir -p "$PHASE_DIR/logs" "$PHASE_DIR/state"
cd "$REPO_ROOT"
"$PYTHON" "$SCRIPT_DIR/build_e4_strict_real_only_queue.py"
"$PYTHON" "$SCRIPT_DIR/phase11_scheduler.py" \
  --gpus "$GPUS" --workers-per-gpu 1 --fail-fast --resume \
  --queue "$PHASE_DIR/jobs/queue_e4_real_only_strict.txt"
echo "E4S real-only strict queue completed"
