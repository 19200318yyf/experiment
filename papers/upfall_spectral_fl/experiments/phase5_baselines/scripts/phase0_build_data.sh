#!/usr/bin/env bash
# 阶段0：环境快照 + manifest + v2 数据 + 验收测试
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE5="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE5/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"
cd "$FLFD_ROOT"

echo "=== 环境快照（安装前）==="
"$VENV" --version > "$PHASE5/environment_before.txt" 2>&1 || true
"$FLFD_ROOT/.venv/bin/pip" freeze > "$PHASE5/requirements_before.txt" 2>/dev/null || true
nvidia-smi > "$PHASE5/gpu_environment.txt" 2>/dev/null || echo "no gpu" > "$PHASE5/gpu_environment.txt"

if [[ -f "$WS/code/baselines/requirements-baselines.txt" ]]; then
  "$FLFD_ROOT/.venv/bin/pip" install -r "$WS/code/baselines/requirements-baselines.txt" -q
fi
"$FLFD_ROOT/.venv/bin/pip" freeze > "$PHASE5/requirements_phase5_lock.txt"

echo "=== 构建 manifest ==="
"$VENV" "$WS/code/tools/build_heldout_manifest.py" --eval-protocol all

echo "=== v1 快照 ==="
"$VENV" "$WS/code/tools/test_protocol_integrity.py" --snapshot-v1

echo "=== 构建 v2 proposed 数据 ==="
"$VENV" "$WS/code/tools/build_proposed_data_v2.py" --protocol all

echo "=== 构建 v2 skeleton 数据（若特征存在）==="
if [[ -f "$WS/data/features/skeleton_mediapipe_pose_v1/skeleton_features.pkl" ]]; then
  "$VENV" "$WS/code/tools/build_skeleton_proposed_data_v2.py"
else
  echo "跳过骨架（特征文件不存在）"
fi

echo "=== 单元测试 ==="
"$VENV" "$WS/code/tools/test_label_schema_v2.py"
"$VENV" "$WS/code/tools/test_protocol_integrity.py"

echo "=== 阶段0 数据准备完成 ==="
