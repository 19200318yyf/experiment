#!/usr/bin/env python3
"""Fail-fast, resumable Phase12 scheduler. One process per GPU shard."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).resolve().with_name("run_phase12_job.py")
STATE = PHASE / "state"


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t"))


def done_job_ids() -> set[str]:
    found = set()
    for done in (PHASE / "runs").glob("*/DONE.json"):
        try:
            payload = json.loads(done.read_text(encoding="utf-8"))
            if payload.get("status") == "DONE":
                found.add(str(payload["job_id"]))
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    job_rows = rows(args.queue)
    completed = done_job_ids() if args.resume else set()
    remaining = [row for row in job_rows if row["job_id"] not in completed]
    print(f"{args.queue.name}: {len(job_rows)} specified, {len(remaining)} remaining GPU={args.gpu}", flush=True)
    STATE.mkdir(parents=True, exist_ok=True)
    shard_pid = STATE / f"scheduler_gpu{args.gpu}.pid"
    shard_pid.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    try:
        for row in remaining:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            command = [sys.executable, str(RUNNER), "--queue", str(args.queue), "--job-id", row["job_id"]]
            print(f"RUN {row['job_id']} GPU={args.gpu}", flush=True)
            completed_process = subprocess.run(command, cwd=PHASE.parents[3], env=env)
            if completed_process.returncode != 0:
                print(f"FAILED {row['job_id']} exit={completed_process.returncode}", flush=True)
                if args.fail_fast:
                    return completed_process.returncode
        (STATE / f"scheduler_gpu{args.gpu}.done").write_text("completed\n", encoding="utf-8")
    finally:
        try:
            shard_pid.unlink()
        except FileNotFoundError:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
