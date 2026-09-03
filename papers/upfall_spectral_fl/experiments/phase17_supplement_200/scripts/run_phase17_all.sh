#!/usr/bin/env bash
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$PHASE_DIR/../../../.." && pwd)"
PYTHON="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$PHASE_DIR/logs" "$PHASE_DIR/state" "$PHASE_DIR/runs" "$PHASE_DIR/analysis"
cd "$REPO_ROOT"
"$PYTHON" "$SCRIPT_DIR/build_phase17_queues.py"
IDLE="$("$PYTHON" - <<'PY'
import subprocess
output = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
for line in output.strip().splitlines():
    index, used = [part.strip() for part in line.split(",")]
    if float(used) <= 100:
        print(index)
        break
else:
    raise SystemExit("no idle GPU for preflight")
PY
)"
echo "preflight GPU=$IDLE"
CUDA_VISIBLE_DEVICES="$IDLE" "$PYTHON" "$SCRIPT_DIR/preflight_phase17.py"
echo "phase17 preflight ok"
exec "$PYTHON" "$SCRIPT_DIR/phase17_pool.py" --queue "$PHASE_DIR/jobs/queue_all.txt"
