#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE/pids/run_all.pid"
LAUNCH_LOG="$PHASE/logs/launcher.log"
mkdir -p "$PHASE/pids" "$PHASE/logs"

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if [[ "$OLD_PID" =~ ^[0-9]+$ ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "Phase 10 is already running: pid=$OLD_PID"
    exit 1
  fi
fi

nohup setsid bash "$SCRIPT_DIR/run_all.sh" >>"$LAUNCH_LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" >"$PID_FILE"
echo "Phase 10 launched: pid=$PID"
echo "status: bash $SCRIPT_DIR/status.sh"

