#!/usr/bin/env bash
set -Eeuo pipefail
PHASE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$PHASE/state/master.pid" ]]; then
  pid="$(cat "$PHASE/state/master.pid")"
  kill "$pid" 2>/dev/null || true
  echo "requested stop for pid=$pid"
else echo "no master.pid"; fi
