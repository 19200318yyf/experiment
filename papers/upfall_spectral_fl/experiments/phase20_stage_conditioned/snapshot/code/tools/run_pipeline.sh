#!/usr/bin/env bash
# 数据准备流水线：manifest → flfd → camera 特征 → proposed
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
FLFD_ROOT="$(cd "$ROOT/../.." && pwd)"
VENV="$FLFD_ROOT/.venv/bin/python"
TOOLS="$ROOT/code/tools"
export PYTHONPATH="$TOOLS"

cd "$FLFD_ROOT"
mkdir -p "$ROOT/manifest" "$ROOT/data"

echo "=== 1/4 构建 manifest ==="
$VENV "$TOOLS/build_manifest.py"

echo "=== 2/4 构建 FL-FD 图像数据 (dev/final, TS+C1) ==="
$VENV "$TOOLS/build_flfd_data.py" --protocol all --mode TS+C1

echo "=== 3/4 提取 Camera MobileNet 特征 ==="
$VENV "$TOOLS/extract_camera_features.py"

echo "=== 4/4 构建 Proposed 数据 ==="
$VENV "$TOOLS/build_proposed_data.py" --protocol all

echo "=== 协议验收 ==="
$VENV "$TOOLS/verify_protocol.py" --check-final-load

echo "数据准备完成"
