#!/usr/bin/env python3
"""Start Phase17 workers on idle GPUs and claim more cards if they free up."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().with_name("phase17_worker.py")
STATE = PHASE / "state"
CLAIMS = STATE / "claims"


def queue_ids(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [row["job_id"] for row in csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")]


def done_ids() -> set[str]:
    found = set()
    for done in (PHASE / "runs").glob("*/DONE.json"):
        try:
            payload = json.loads(done.read_text(encoding="utf-8"))
            if payload.get("status") == "DONE":
                found.add(str(payload["job_id"]))
        except (OSError, json.JSONDecodeError, KeyError):
            continue
    return found


def failed_ids() -> set[str]:
    if not CLAIMS.exists():
        return set()
    return {path.stem for path in CLAIMS.glob("*.failed")}


def gpu_memory_mib() -> dict[int, int]:
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    used: dict[int, int] = {}
    for line in output.strip().splitlines():
        index_text, mem_text = [part.strip() for part in line.split(",")]
        used[int(index_text)] = int(float(mem_text))
    return used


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


def unclaimed_ids(path: Path) -> list[str]:
    done = done_ids()
    failed = failed_ids()
    active = set()
    if CLAIMS.exists():
        for claim in CLAIMS.glob("*.claimed"):
            job_id = claim.stem
            if job_id in done or job_id in failed:
                continue
            if claim_is_active(claim):
                active.add(job_id)
    return [job_id for job_id in queue_ids(path) if job_id not in done and job_id not in failed and job_id not in active]


def live_workers() -> dict[str, int]:
    live: dict[str, int] = {}
    for path in STATE.glob("worker_gpu*.pid"):
        gpu = path.name.removeprefix("worker_gpu").removesuffix(".pid")
        try:
            pid = int(path.read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            continue
        if pid_alive(pid):
            live[gpu] = pid
        else:
            path.unlink(missing_ok=True)
    return live


def start_worker(queue: Path, gpu: int, log_dir: Path) -> subprocess.Popen:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"gpu{gpu}.out"
    handle = log_path.open("a", encoding="utf-8")
    handle.write(f"\n# start worker gpu={gpu}\n")
    handle.flush()
    process = subprocess.Popen(
        [sys.executable, str(WORKER), "--queue", str(queue), "--gpu", str(gpu), "--fail-fast"],
        cwd=PHASE.parents[3],
        stdout=handle,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    print(f"started worker gpu={gpu} pid={process.pid}", flush=True)
    return process


def remaining(queue: Path) -> int:
    return len(unclaimed_ids(queue))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, default=PHASE / "jobs" / "queue_all.txt")
    parser.add_argument("--idle-mib", type=int, default=100)
    parser.add_argument("--poll-seconds", type=int, default=90)
    parser.add_argument("--confirm-idle", type=int, default=2)
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    log_dir = PHASE / "logs"
    idle_streak: dict[int, int] = {}
    workers: dict[int, subprocess.Popen] = {}

    def maybe_start(gpu: int, *, immediate: bool) -> None:
        if remaining(args.queue) == 0:
            return
        if gpu in workers and workers[gpu].poll() is None:
            return
        if str(gpu) in live_workers():
            return
        used = gpu_memory_mib().get(gpu, 10**9)
        if used > args.idle_mib:
            idle_streak[gpu] = 0
            return
        idle_streak[gpu] = idle_streak.get(gpu, 0) + 1
        if immediate or idle_streak[gpu] >= args.confirm_idle:
            workers[gpu] = start_worker(args.queue, gpu, log_dir)
            idle_streak[gpu] = 0

    first = [gpu for gpu, used in gpu_memory_mib().items() if used <= args.idle_mib]
    if not first:
        print("no idle GPU at launch; waiting", flush=True)
    for gpu in first:
        maybe_start(gpu, immediate=True)

    exit_code = 0
    queued = set(queue_ids(args.queue))
    total = len(queued)
    while True:
        still: dict[int, subprocess.Popen] = {}
        for gpu, proc in workers.items():
            code = proc.poll()
            if code is None:
                still[gpu] = proc
            elif code != 0:
                exit_code = code
        workers = still
        n_left = remaining(args.queue)
        n_done = len(done_ids() & queued)
        n_fail = len(failed_ids() & queued)
        print(
            f"status done={n_done}/{total} failed={n_fail} unclaimed={n_left} workers={sorted(workers)}",
            flush=True,
        )
        if n_fail and (STATE / "STOP").exists() and not workers:
            return exit_code or 1
        if n_done + n_fail >= total and not workers:
            return 0 if n_fail == 0 else (exit_code or 1)
        if n_left > 0:
            for gpu in gpu_memory_mib():
                maybe_start(gpu, immediate=False)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
