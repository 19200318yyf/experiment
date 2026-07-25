#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG="$PHASE/logs/run_all_$(date +%Y%m%d).log"
mkdir -p "$PHASE/logs" "$PHASE/pids" "$PHASE/runs"
exec >> "$LOG" 2>&1

echo "[$(date '+%F %T')] ===== Phase 9 完整开发实验开始（15 次） ====="
bash "$SCRIPT_DIR/run_queue.sh" "$PHASE/jobs/queue_all.txt"
STATUS=$?
echo "[$(date '+%F %T')] ===== Phase 9 完整开发实验结束 status=$STATUS ====="
if [[ "$STATUS" -ne 0 ]]; then
  exit "$STATUS"
fi

VENV="${VENV:-$(cd "$PHASE/../../../.." && pwd)/.venv/bin/python}"
GENERATED="$PHASE/generated"
FINAL_QUEUE="$GENERATED/queue_final.txt"
mkdir -p "$GENERATED"

echo "[$(date '+%F %T')] ===== 仅依据开发集结果选择最终方案 ====="
"$VENV" "$PHASE/analysis/summarize_results.py" \
  --output-dir "$GENERATED" --prepare-final-queue "$FINAL_QUEUE"
STATUS=$?
if [[ "$STATUS" -ne 0 ]]; then
  echo "开发结果不完整，未触碰 final v2，status=$STATUS" >&2
  exit "$STATUS"
fi

echo "[$(date '+%F %T')] ===== final v2 独立测试开始（3 次） ====="
bash "$SCRIPT_DIR/run_queue.sh" "$FINAL_QUEUE"
STATUS=$?
if [[ "$STATUS" -ne 0 ]]; then
  exit "$STATUS"
fi

echo "[$(date '+%F %T')] ===== 汇总结果并生成论文图 ====="
if ! "$VENV" "$PHASE/analysis/summarize_results.py" --output-dir "$GENERATED"; then
  echo "最终结果汇总失败" >&2
  exit 4
fi
if ! "$VENV" "$PHASE/analysis/benchmark_models.py" --output-dir "$GENERATED"; then
  echo "复杂度与时延统计失败" >&2
  exit 5
fi
if ! "$VENV" "$PHASE/analysis/plot_results.py" --output-dir "$GENERATED/figures"; then
  echo "论文图生成失败" >&2
  exit 6
fi
echo "[$(date '+%F %T')] ===== Phase 9 全部完成 ====="
