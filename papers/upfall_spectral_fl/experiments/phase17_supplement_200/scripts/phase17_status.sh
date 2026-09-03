#!/usr/bin/env bash
set -euo pipefail
PHASE="$(cd "$(dirname "$0")/.." && pwd)"
total=$(grep -cv '^#' "$PHASE/jobs/queue_all.txt" 2>/dev/null || echo 0)
total=$((total - 1))
done_n=$(find "$PHASE/runs" -name DONE.json 2>/dev/null | wc -l)
fail_n=$(find "$PHASE/state/claims" -name '*.failed' 2>/dev/null | wc -l)
echo "DONE $done_n / $total  FAILED $fail_n"
ls "$PHASE/state"/worker_gpu*.pid 2>/dev/null || echo "workers: (none)"
tail -n 4 "$PHASE/logs"/gpu*.out 2>/dev/null || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
