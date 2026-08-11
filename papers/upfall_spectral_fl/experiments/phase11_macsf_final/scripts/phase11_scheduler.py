#!/usr/bin/env python3
"""Small fail-fast, resumable queue scheduler for the cloud GPUs."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
RUNNER = Path(__file__).resolve().with_name("run_phase11_job.py")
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


def gpu_for(index: int, gpus: list[str]) -> str | None:
    return None if not gpus else gpus[index % len(gpus)]


def run_queue(queue: Path, *, gpus: list[str], workers_per_gpu: int, fail_fast: bool, resume: bool) -> int:
    job_rows = rows(queue)
    completed = done_job_ids() if resume else set()
    remaining = [row for row in job_rows if row["job_id"] not in completed]
    print(f"{queue.name}: {len(job_rows)} specified, {len(remaining)} remaining")
    if not remaining:
        return 0
    # A single process per GPU is deliberate: the model is small but the data
    # loader and CUDA allocator are shared resources on the target server.
    if workers_per_gpu != 1:
        raise ValueError("Phase11 currently supports workers_per_gpu=1 only")
    for index, row in enumerate(remaining):
        env = os.environ.copy()
        gpu = gpu_for(index, gpus)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = gpu
        command = [sys.executable, str(RUNNER), "--queue", str(queue), "--job-id", row["job_id"]]
        print(f"RUN {row['job_id']}" + (f" GPU={gpu}" if gpu is not None else ""), flush=True)
        completed_process = subprocess.run(command, cwd=PHASE.parents[3], env=env)
        if completed_process.returncode != 0:
            print(f"FAILED {row['job_id']} exit={completed_process.returncode}", flush=True)
            if fail_fast:
                return completed_process.returncode
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, action="append", required=True)
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.gpus == "auto":
        gpus = [str(index) for index in range(int(os.environ.get("PHASE11_GPU_COUNT", "0")))]
    else:
        gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "scheduler.pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    try:
        for queue in args.queue:
            code = run_queue(queue, gpus=gpus, workers_per_gpu=args.workers_per_gpu, fail_fast=args.fail_fast, resume=args.resume)
            if code:
                return code
    finally:
        try:
            (STATE / "scheduler.pid").unlink()
        except FileNotFoundError:
            pass
    (STATE / "scheduler.done").write_text("completed\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
