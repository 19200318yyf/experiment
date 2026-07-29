#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE="$(cd "$PHASE/../.." && pwd)"
REPO="$(cd "$WORKSPACE/../.." && pwd)"
PYTHON="${VENV:-$REPO/.venv/bin/python}"
export PYTHONPATH="$WORKSPACE/code:$WORKSPACE/code/tools:$WORKSPACE/code/baselines:$WORKSPACE/code/proposed:$REPO"

"$PYTHON" "$SCRIPT_DIR/build_strict_manifests.py"
"$PYTHON" "$WORKSPACE/code/tools/build_proposed_data_v2.py" --protocol strict_heldout
"$PYTHON" "$WORKSPACE/code/tools/build_proposed_data_v2.py" --protocol heldout
FLFD_DIR="$WORKSPACE/data/protocol_dev_v2_fallpos/flfd/TS+C1"
if [[ ! -s "$FLFD_DIR/train.pkl" || ! -s "$FLFD_DIR/val.pkl" ]]; then
  "$PYTHON" "$WORKSPACE/code/tools/build_flfd_data_v2.py" --protocol dev_v2 --mode TS+C1
fi
FRONTEND="$WORKSPACE/experiments/phase5_baselines/checkpoints/tinycfl_frontend"
for TASK in binary multiclass; do
  if [[ ! -s "$FRONTEND/imu_encoder_${TASK}_dev_s42.pt" || ! -s "$FRONTEND/video_encoder_${TASK}_dev_s42.pt" ]]; then
    "$PYTHON" "$WORKSPACE/code/baselines/tinycfl/pretrain_frontend.py" \
      --task "$TASK" --seed 42 --epochs 40 --ckpt-dir "$FRONTEND"
  fi
done
"$PYTHON" "$SCRIPT_DIR/preflight.py" --require-data
echo "Phase 10 protocol data and adapted-baseline prerequisites prepared"
