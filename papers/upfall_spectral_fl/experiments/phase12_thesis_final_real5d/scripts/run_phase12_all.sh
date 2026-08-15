#!/usr/bin/env bash
# Two idle GPUs, disjoint shards, then A4PLR E6 inference. Does not touch Phase11 runs.
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PHASE_DIR/../../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
GPU0="${PHASE12_GPU0:-5}"
GPU1="${PHASE12_GPU1:-7}"
mkdir -p "$PHASE_DIR/logs" "$PHASE_DIR/state" "$PHASE_DIR/runs"
cd "$REPO_ROOT"
"$PYTHON" "$SCRIPT_DIR/build_phase12_queues.py"
"$PYTHON" "$SCRIPT_DIR/preflight_phase12.py" --require-data

"$PYTHON" "$SCRIPT_DIR/phase12_scheduler.py" --queue "$PHASE_DIR/jobs/queue_shard0.txt" --gpu "$GPU0" --fail-fast --resume \
  > "$PHASE_DIR/logs/shard0.out" 2>&1 &
pid0=$!
echo "$pid0" > "$PHASE_DIR/state/shard0.pid"

"$PYTHON" "$SCRIPT_DIR/phase12_scheduler.py" --queue "$PHASE_DIR/jobs/queue_shard1.txt" --gpu "$GPU1" --fail-fast --resume \
  > "$PHASE_DIR/logs/shard1.out" 2>&1 &
pid1=$!
echo "$pid1" > "$PHASE_DIR/state/shard1.pid"

echo "started shard0 pid=$pid0 gpu=$GPU0"
echo "started shard1 pid=$pid1 gpu=$GPU1"
fail=0
wait "$pid0" || fail=1
wait "$pid1" || fail=1
if [[ "$fail" != 0 ]]; then
  echo "training shard failed" >&2
  exit 1
fi
"$PYTHON" "$SCRIPT_DIR/run_phase12_robustness.py" --require-complete
echo "Phase12 training + A4PLR E6 completed"
