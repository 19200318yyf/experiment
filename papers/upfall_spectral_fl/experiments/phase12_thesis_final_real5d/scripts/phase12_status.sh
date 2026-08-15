#!/usr/bin/env bash
set -Eeuo pipefail
PHASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
printf 'phase=%s\n' "$PHASE"
for shard in shard0 shard1; do
  if [[ -f "$PHASE/state/${shard}.pid" ]]; then
    pid="$(cat "$PHASE/state/${shard}.pid")"
    if kill -0 "$pid" 2>/dev/null; then echo "$shard=RUNNING pid=$pid"; else echo "$shard=STALE pid=$pid"; fi
  else echo "$shard=NOT_STARTED"; fi
done
find "$PHASE/runs" -name DONE.json -type f 2>/dev/null | wc -l | awk '{print "completed_runs=" $1}'
tail -n 8 "$PHASE/logs/shard0.out" 2>/dev/null || true
tail -n 8 "$PHASE/logs/shard1.out" 2>/dev/null || true
