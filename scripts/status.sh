#!/usr/bin/env bash
# Show status of background FL-FD jobs and tail recent logs.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
LOG_DIR="$ROOT/logs"

echo "=== FL-FD background jobs ==="
found=0
if [[ -d "$LOG_DIR" ]]; then
  for pid_file in "$LOG_DIR"/*.pid; do
    [[ -f "$pid_file" ]] || continue
    found=1
    name="$(basename "$pid_file" .pid)"
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      echo "[RUNNING] $name PID=$pid"
    else
      echo "[DONE]    $name PID=$pid (process exited)"
    fi
  done
fi
if [[ "$found" -eq 0 ]]; then
  echo "No PID files in logs/"
fi

echo ""
echo "=== Latest logs ==="
if [[ -d "$LOG_DIR" ]]; then
  ls -1t "$LOG_DIR"/*.log 2>/dev/null | head -5 | while read -r log; do
    echo "--- $(basename "$log") (last 8 lines) ---"
    tail -n 8 "$log" 2>/dev/null || true
    echo ""
  done
else
  echo "No logs yet."
fi

echo "=== results.csv (last 5 rows) ==="
if [[ -f "$ROOT/outputs/results.csv" ]]; then
  tail -n 5 "$ROOT/outputs/results.csv"
else
  echo "No results yet."
fi
