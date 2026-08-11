#!/usr/bin/env bash
set -Eeuo pipefail
PHASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
printf 'phase=%s\n' "$PHASE"
if [[ -f "$PHASE/state/master.pid" ]]; then
  pid="$(cat "$PHASE/state/master.pid")"
  if kill -0 "$pid" 2>/dev/null; then echo "master=RUNNING pid=$pid"; else echo "master=STALE pid=$pid"; fi
else echo "master=NOT_STARTED"; fi
find "$PHASE/runs" -name DONE.json -type f 2>/dev/null | wc -l | awk '{print "completed_runs=" $1}'
find "$PHASE/runs" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l | awk '{print "run_directories=" $1}'
tail -n 20 "$PHASE/logs/master.out" 2>/dev/null || true
