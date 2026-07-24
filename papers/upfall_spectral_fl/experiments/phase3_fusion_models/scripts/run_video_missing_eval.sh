#!/usr/bin/env bash
# 阶段2：样本级视频缺失评估（不重新训练）
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

echo "=== 阶段2：视频缺失评估 ==="
$VENV "$WS/code/tools/run_video_missing_eval.py"
echo "=== 汇总 ==="
$VENV "$WS/code/tools/summarize_video_missing.py"
