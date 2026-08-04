#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
PID_FILE="$PHASE/pids/supplemental.pid"
OUTPUT="$PHASE/generated_adam_aligned/supplemental"

if [[ -f "$PID_FILE" ]]; then
  PID="$(cat "$PID_FILE")"
  if [[ "$PID" =~ ^[0-9]+$ ]] && kill -0 "$PID" 2>/dev/null; then
    echo "state=running pid=$PID"
  else
    echo "state=not-running last_pid=$PID"
  fi
else
  echo "state=not-started"
fi

if [[ -d "$OUTPUT/participating_robustness" ]]; then
  PARTICIPATING=$(find "$OUTPUT/participating_robustness" -name robustness_metrics.json -type f | wc -l)
else
  PARTICIPATING=0
fi
if [[ -d "$OUTPUT/strict_robustness" ]]; then
  STRICT=$(find "$OUTPUT/strict_robustness" -name robustness_metrics.json -type f | wc -l)
else
  STRICT=0
fi
echo "participating_robustness=$PARTICIPATING/10"
echo "strict_robustness=$STRICT/50"

if [[ -f "$OUTPUT/clinical/clinical_summary.json" ]]; then
  echo "clinical_analysis=complete"
else
  echo "clinical_analysis=pending"
fi

LATEST_LOG=$(ls -1t "$PHASE"/logs/supplemental_*.log 2>/dev/null | head -n 1 || true)
if [[ -n "$LATEST_LOG" ]]; then
  echo "log=$LATEST_LOG"
  tail -n 12 "$LATEST_LOG"
fi
