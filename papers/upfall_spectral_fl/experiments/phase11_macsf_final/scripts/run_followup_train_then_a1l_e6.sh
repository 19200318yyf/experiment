#!/usr/bin/env bash
# GPU 上串行：仅实部严格 25 次训练 → 时域门控 E6 推理（仅严格协议）。
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PHASE_DIR/../../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
export PHASE11_GPUS="${PHASE11_GPUS:-0}"
bash "$SCRIPT_DIR/run_e4_real_only_strict.sh"
"$PYTHON" "$SCRIPT_DIR/run_a1l_robustness.py"
echo "follow-up training and A1L E6 finished"
