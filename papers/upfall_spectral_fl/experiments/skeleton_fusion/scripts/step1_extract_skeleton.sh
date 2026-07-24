#!/usr/bin/env bash
# 第一步：离线提取 Trial 1/2、Camera1 骨架（试点）
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"
# 若本机有代理，自动使用（避免 pip/模型下载 SSL 失败）
export HTTP_PROXY="${HTTP_PROXY:-http://127.0.0.1:7897}"
export HTTPS_PROXY="${HTTPS_PROXY:-http://127.0.0.1:7897}"

MODEL_DIR="$WS/data/features/skeleton_mediapipe_pose_v1/models"
LOCAL_SRC="$HOME/mdpi2025/Fall_Multimodal-main/datasets/upfall/pose_landmarker_lite.task"

echo "=== 安装 mediapipe（若尚未安装）==="
if ! "$VENV" -c "import mediapipe" 2>/dev/null; then
  "$VENV" -m pip install -q mediapipe \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --trusted-host pypi.tuna.tsinghua.edu.cn || {
    echo "mediapipe 安装失败，请手动执行:"
    echo "  $VENV -m pip install mediapipe -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn"
    exit 1
  }
fi

echo "=== 准备姿态模型 ==="
mkdir -p "$MODEL_DIR"
if [[ ! -s "$MODEL_DIR/pose_landmarker_lite.task" && -f "$LOCAL_SRC" ]]; then
  cp "$LOCAL_SRC" "$MODEL_DIR/pose_landmarker_lite.task"
  echo "已从本地复制: $LOCAL_SRC"
fi

echo "=== 提取骨架特征（Trial 1,2）==="
"$VENV" "$WS/code/tools/extract_skeleton_features.py" \
  --trials 1,2 \
  --output-dir "$WS/data/features/skeleton_mediapipe_pose_v1"

echo "=== 质量统计 ==="
"$VENV" "$WS/code/tools/analyze_skeleton_quality.py"

echo "=== 构建 proposed_skeleton 数据 ==="
"$VENV" "$WS/code/tools/build_skeleton_proposed_data.py" --protocol all

echo "=== 第一步完成 ==="
