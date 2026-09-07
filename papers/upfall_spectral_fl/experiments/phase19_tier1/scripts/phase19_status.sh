#!/usr/bin/env bash
set -euo pipefail
PHASE="$(cd "$(dirname "$0")/.." && pwd)"
queue="${1:-$PHASE/jobs/queue_B8_tier1.txt}"
python3 - <<PY
import csv, json
from pathlib import Path
phase = Path("$PHASE")
queue = Path("$queue")
ids = []
if queue.exists():
    with queue.open(encoding="utf-8", newline="") as handle:
        ids = [row["job_id"] for row in csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")]
done = set()
for path in (phase / "runs").glob("*/DONE.json"):
    try:
        payload = json.loads(path.read_text())
        if payload.get("status") == "DONE":
            done.add(str(payload["job_id"]))
    except Exception:
        pass
failed = {p.stem for p in (phase / "state" / "claims").glob("*.failed")} if (phase / "state" / "claims").exists() else set()
print(f"DONE {len(done & set(ids))} / {len(ids)}  FAILED {len(failed & set(ids))}")
PY
ls "$PHASE/state"/worker_gpu*.pid 2>/dev/null || echo "workers: (none)"
tail -n 2 "$PHASE/logs"/gpu*.out 2>/dev/null || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
