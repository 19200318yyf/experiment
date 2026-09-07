#!/usr/bin/env python3
"""Claim the next unfinished Phase18 job and run it on one GPU."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).resolve().with_name("run_phase18_job.py")
STATE = PHASE / "state"
CLAIMS = STATE / "claims"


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


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def claim_is_active(path: Path) -> bool:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return pid_alive(int(payload["pid"]))
    except (OSError, json.JSONDecodeError, KeyError, ValueError):
        return False


def try_claim(job_id: str, gpu: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    path = CLAIMS / f"{job_id}.claimed"
    if path.exists() and claim_is_active(path):
        return False
    if path.exists() and not claim_is_active(path):
        if (CLAIMS / f"{job_id}.failed").exists():
            return False
        path.unlink(missing_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(
            {"job_id": job_id, "gpu": gpu, "pid": os.getpid(), "claimed_at": datetime.now(timezone.utc).isoformat()},
            handle,
        )
        handle.write("\n")
    return True


def next_job(job_rows: list[dict[str, str]], gpu: str) -> dict[str, str] | None:
    completed = done_job_ids()
    if (STATE / "STOP").exists():
        return None
    for row in job_rows:
        job_id = row["job_id"]
        if job_id in completed or (CLAIMS / f"{job_id}.failed").exists():
            continue
        if try_claim(job_id, gpu):
            return row
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    job_rows = rows(args.queue)
    STATE.mkdir(parents=True, exist_ok=True)
    pid_path = STATE / f"worker_gpu{args.gpu}.pid"
    pid_path.write_text(str(os.getpid()) + "\n", encoding="utf-8")
    try:
        while True:
            row = next_job(job_rows, args.gpu)
            if row is None:
                print(f"GPU={args.gpu} no remaining jobs", flush=True)
                return 0
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            command = [sys.executable, str(RUNNER), "--queue", str(args.queue), "--job-id", row["job_id"], "--quiet"]
            print(f"RUN {row['job_id']} GPU={args.gpu}", flush=True)
            completed_process = subprocess.run(command, cwd=PHASE.parents[3], env=env)
            if completed_process.returncode != 0:
                (CLAIMS / f"{row['job_id']}.failed").write_text(
                    f"exit={completed_process.returncode}\n", encoding="utf-8"
                )
                print(f"FAILED {row['job_id']} exit={completed_process.returncode}", flush=True)
                if args.fail_fast:
                    (STATE / "STOP").write_text(row["job_id"] + "\n", encoding="utf-8")
                    return completed_process.returncode
    finally:
        pid_path.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
