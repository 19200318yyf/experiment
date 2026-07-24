#!/usr/bin/env bash
# MD 模型视频缺失评估：full + robust 双 checkpoint
set -euo pipefail
WS="$(cd "$(dirname "$0")/../../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"
export PYTHONPATH="$WS/code/tools"

for CKPT in full robust; do
  echo "=== MD 评估 ckpt=$CKPT ==="
  $VENV "$WS/code/tools/run_video_missing_eval.py" \
    --phase-ckpt phase3_modality_dropout \
    --phase-eval "phase3_video_missing_md_${CKPT}" \
    --ckpt-type "$CKPT" \
    --variants A0LMD,A1LIMD
done

echo "=== 汇总 ==="
$VENV "$WS/code/tools/summarize_video_missing_md.py"
