#!/usr/bin/env bash
# 串行队列：一次只跑一个 run，完成后再跑下一个
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WS="$(cd "$PHASE/../.." && pwd)"
FLFD_ROOT="$(cd "$WS/../.." && pwd)"
QUEUE="${1:-$PHASE/jobs/queue_all.txt}"
RUNS="$PHASE/runs"
mkdir -p "$RUNS" "$PHASE/logs"
export PYTHONPATH="$WS/code/tools:$WS/code:$WS/code/baselines:$WS/code/proposed"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
VENV="${VENV:-$FLFD_ROOT/.venv/bin/python}"

cd "$FLFD_ROOT"
TOTAL=$(grep -cve '^\s*$' -e '^\s*#' "$QUEUE" || true)
IDX=0
echo "[$(date '+%F %T')] 串行队列开始: $QUEUE（共 ${TOTAL} 项，一次仅 1 个 GPU 任务）"

while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" =~ ^[[:space:]]*# ]] && continue
  read -r METHOD TASK SEED PROTO <<< "$line"
  PROTO="${PROTO:-participating}"
  if [[ "$PROTO" == "final_v2" ]]; then
    PROFILE="r50lin_qcvnorm_finalv2"
  else
    PROFILE="r50lin_qcvnorm_v2fp"
  fi
  IDX=$((IDX + 1))
  echo "[$(date '+%F %T')] >>> [$IDX/${TOTAL}] $METHOD $TASK s$SEED proto=$PROTO"
  if "$VENV" "$WS/code/baselines/run_phase5.py" \
    --method "$METHOD" \
    --eval-protocol "$PROTO" \
    --task "$TASK" \
    --seed "$SEED" \
    --rounds 50 \
    --epochs 50 \
    --primary-metric accuracy \
    --run-profile "$PROFILE" \
    --output-dir "$RUNS" \
    --quiet; then
    echo "[$(date '+%F %T')] <<< [$IDX/${TOTAL}] 成功"
  else
    echo "[$(date '+%F %T')] !!! [$IDX/${TOTAL}] 失败（继续下一项）: $line"
  fi
done < "$QUEUE"

echo "[$(date '+%F %T')] 串行队列全部结束: $QUEUE"
