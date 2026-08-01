#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
QUEUE="${1:?queue path is required}"
RUNS="$PHASE/runs"
PYTHON="${VENV:-$REPO/.venv/bin/python}"

mkdir -p "$RUNS" "$PHASE/logs" "$PHASE/pids" "$PHASE/generated"
export PYTHONPATH="$WORKSPACE/code:$WORKSPACE/code/tools:$WORKSPACE/code/baselines:$WORKSPACE/code/proposed"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Python environment is not executable: $PYTHON" >&2
  exit 2
fi
if [[ ! -f "$QUEUE" ]]; then
  echo "Queue not found: $QUEUE" >&2
  exit 2
fi

TOTAL="$(grep -cve '^[[:space:]]*$' -e '^[[:space:]]*#' "$QUEUE" || true)"
INDEX=0
echo "[$(date '+%F %T')] queue=$QUEUE jobs=$TOTAL git=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"

while IFS=$'\t' read -r METHOD VARIANT TASK SEED PROTOCOL EVAL_SPLIT PROFILE SEGMENTS FFT_LENGTH WINDOW KEEP_DC || [[ -n "${METHOD:-}" ]]; do
  [[ -z "${METHOD:-}" || "$METHOD" == \#* ]] && continue
  INDEX=$((INDEX + 1))
  PROTOCOL_PATH="$WORKSPACE/data/$PROTOCOL"
  echo "[$(date '+%F %T')] [$INDEX/$TOTAL] method=$METHOD variant=$VARIANT task=$TASK seed=$SEED protocol=$PROTOCOL"
  CHECK_ARGS=(
    --runs "$RUNS" --method "$METHOD" --variant "$VARIANT" --task "$TASK" --seed "$SEED"
    --protocol-dir "$PROTOCOL" --eval-split "$EVAL_SPLIT" --run-profile "$PROFILE"
    --spectral-num-segments "$SEGMENTS" --spectral-fft-length "$FFT_LENGTH"
    --spectral-window "$WINDOW" --spectral-keep-dc "$KEEP_DC"
    --optimizer sgd --learning-rate 0.01 --rounds 50 --batch-size 4
    --local-epochs 3 --clients-per-round 12 --fedprox-mu 0.01
  )
  if "$PYTHON" "$SCRIPT_DIR/check_completed.py" "${CHECK_ARGS[@]}" >/dev/null 2>&1; then
    echo "[$(date '+%F %T')] [$INDEX/$TOTAL] complete; skipped"
    continue
  fi
  COMMAND=(
    "$PYTHON" "$SCRIPT_DIR/run_unified.py"
    --method "$METHOD" --variant "$VARIANT" --task "$TASK" --seed "$SEED"
    --protocol-dir "$PROTOCOL_PATH" --eval-split "$EVAL_SPLIT" --run-profile "$PROFILE"
    --rounds 50 --batch-size 4 --local-epochs 3 --lr 0.01 --clients-per-round 12
    --optimizer sgd --fedprox-mu 0.01 --spectral-num-segments "$SEGMENTS"
    --spectral-window "$WINDOW" --output-dir "$RUNS" --quiet
  )
  [[ "$FFT_LENGTH" != "-" ]] && COMMAND+=(--spectral-fft-length "$FFT_LENGTH")
  [[ "$KEEP_DC" == "0" ]] && COMMAND+=(--spectral-drop-dc)
  "${COMMAND[@]}"
done < "$QUEUE"

echo "[$(date '+%F %T')] queue complete: $QUEUE"
