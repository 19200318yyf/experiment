#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE="${1:-$PHASE/jobs/queue_injection.txt}"
RUNS="$PHASE/runs"
DEFAULT_PROFILE="r50lin_refine_v2fp"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"

mkdir -p "$RUNS" "$PHASE/logs" "$PHASE/pids"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ ! -x "$VENV" ]]; then
  echo "Python 环境不可执行: $VENV" >&2
  exit 2
fi
if [[ ! -f "$QUEUE" ]]; then
  echo "队列不存在: $QUEUE" >&2
  exit 2
fi

cd "$FLFD_ROOT"
TOTAL=$(grep -cve '^\s*$' -e '^\s*#' "$QUEUE" || true)
INDEX=0
FAILURES=0
echo "[$(date '+%F %T')] 队列开始: $QUEUE，共 $TOTAL 项"
echo "git_commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "python=$VENV cuda_visible_devices=$CUDA_VISIBLE_DEVICES default_profile=$DEFAULT_PROFILE"

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
  read -r METHOD TASK SEED PROTOCOL PROFILE <<< "$line"
  PROTOCOL="${PROTOCOL:-participating}"
  PROFILE="${PROFILE:-$DEFAULT_PROFILE}"
  INDEX=$((INDEX + 1))
  echo "[$(date '+%F %T')] >>> [$INDEX/$TOTAL] $METHOD $TASK seed=$SEED protocol=$PROTOCOL"
  if "$VENV" "$SCRIPT_DIR/check_completed.py" \
      --runs "$RUNS" --method "$METHOD" --task "$TASK" --seed "$SEED" \
      --protocol "$PROTOCOL" --profile "$PROFILE"; then
    echo "[$(date '+%F %T')] <<< [$INDEX/$TOTAL] 已存在完整结果，跳过"
    continue
  fi
  if "$VENV" "$WS/code/baselines/run_phase5.py" \
      --method "$METHOD" \
      --eval-protocol "$PROTOCOL" \
      --task "$TASK" \
      --seed "$SEED" \
      --rounds 50 \
      --epochs 50 \
      --primary-metric accuracy \
      --run-profile "$PROFILE" \
      --output-dir "$RUNS" \
      --quiet; then
    echo "[$(date '+%F %T')] <<< [$INDEX/$TOTAL] 成功"
  else
    FAILURES=$((FAILURES + 1))
    echo "[$(date '+%F %T')] !!! [$INDEX/$TOTAL] 失败: $line" >&2
  fi
done < "$QUEUE"

echo "[$(date '+%F %T')] 队列结束: total=$TOTAL failures=$FAILURES"
[[ "$FAILURES" -eq 0 ]]
