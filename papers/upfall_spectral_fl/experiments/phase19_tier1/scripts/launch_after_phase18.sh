#!/usr/bin/env bash
# After Phase18 pool exits, run batch-8 on idle GPUs only (≤100 MiB).
# Does not kill other processes. Sequential: 8-1 cosine → 8-2 central → 8-3 unimodal P2.
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P19="$(cd "$SCRIPT_DIR/.." && pwd)"
P18="$(cd "$P19/../phase18_roster" && pwd)"
REPO_ROOT="$(cd "$P19/../../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$P19/logs" "$P19/state" "$P19/runs" "$P19/analysis" "$P19/jobs"
cd "$REPO_ROOT"

echo "===== $(date -Is) build Phase19 queues ====="
"$PYTHON" "$SCRIPT_DIR/build_queues.py"

wait_phase18() {
  echo "===== $(date -Is) wait for Phase18 pool ====="
  while true; do
    if pgrep -f "phase18_pool.py --queue .*phase18_roster/jobs/queue_priority.txt" >/dev/null 2>&1; then
      echo "$(date -Is) Phase18 pool still running"
      sleep 120
      continue
    fi
    live=0
    for pidfile in "$P18/state"/worker_gpu*.pid; do
      [[ -f "$pidfile" ]] || continue
      pid="$(cat "$pidfile" 2>/dev/null || true)"
      if [[ -n "${pid}" ]] && kill -0 "$pid" 2>/dev/null; then
        live=1
      fi
    done
    if [[ "$live" -eq 1 ]]; then
      echo "$(date -Is) Phase18 workers still live"
      sleep 60
      continue
    fi
    break
  done
  echo "===== $(date -Is) Phase18 idle; start batch 8 ====="
}

wait_phase18

run_queue() {
  local queue="$1"
  echo "===== $(date -Is) pool $queue ====="
  "$PYTHON" "$SCRIPT_DIR/phase19_pool.py" --queue "$P19/jobs/$queue"
}

run_queue queue_B8_cosine1d.txt
run_queue queue_B8_central.txt
run_queue queue_B8_unimodal_p2.txt

echo "===== $(date -Is) batch 8 finished ====="
