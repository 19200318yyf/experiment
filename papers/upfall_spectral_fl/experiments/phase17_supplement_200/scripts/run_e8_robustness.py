#!/usr/bin/env python3
"""E8 input-degradation suite on 200-round strict checkpoints (no training).

Uses selected-model `model.pt` (not round50_checkpoint.pt). Main grid is
Phase15 strict MACSF 11-class (25 runs); optional binary column uses Phase17
E5 strict MACSF (25 runs).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import PHASE, PHASE15, setup_import_paths

setup_import_paths()
from revision.robustness_runner import run_robustness_suite  # noqa: E402

BEST_CKPT = ("model.pt", "best_model.pt")
OUT = PHASE / "analysis" / "e8_robustness"
CLAIMS = PHASE / "state" / "e8_claims"
N_CONDITIONS = 22


def _done_payload(run_dir: Path) -> dict:
    return json.loads((run_dir / "DONE.json").read_text(encoding="utf-8"))


def _config(run_dir: Path) -> dict:
    return json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))


def collect_jobs() -> list[dict]:
    jobs: list[dict] = []
    for done_path in sorted((PHASE15 / "runs").glob("*/DONE.json")):
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        job_id = str(payload.get("job_id", ""))
        if payload.get("status") != "DONE" or not job_id.startswith("A2_") or "A4PLR" not in job_id:
            continue
        run_dir = done_path.parent
        config = _config(run_dir)
        jobs.append({
            "job_id": f"E8_mc_{job_id}",
            "group": "multiclass",
            "source_job": job_id,
            "run_dir": str(run_dir),
            "protocol_dir": config["protocol_dir"],
            "eval_split": config["eval_split"],
            "fold": int(payload.get("fold", -1)),
            "seed": int(payload.get("seed", config["seed"])),
        })
    for done_path in sorted((PHASE / "runs").glob("*/DONE.json")):
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        job_id = str(payload.get("job_id", ""))
        if payload.get("status") != "DONE" or not job_id.startswith("E5_strict_"):
            continue
        run_dir = done_path.parent
        config = _config(run_dir)
        jobs.append({
            "job_id": f"E8_bin_{job_id}",
            "group": "binary",
            "source_job": job_id,
            "run_dir": str(run_dir),
            "protocol_dir": config["protocol_dir"],
            "eval_split": config["eval_split"],
            "fold": int(payload.get("fold", -1)),
            "seed": int(payload.get("seed", config["seed"])),
        })
    return jobs


def output_dir_for(job: dict) -> Path:
    return OUT / job["group"] / job["source_job"]


def is_complete(job: dict) -> bool:
    metrics_path = output_dir_for(job) / "robustness_metrics.json"
    if not metrics_path.exists():
        return False
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return len(payload.get("conditions", {})) >= N_CONDITIONS


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def try_claim(job_id: str) -> bool:
    CLAIMS.mkdir(parents=True, exist_ok=True)
    path = CLAIMS / f"{job_id}.claimed"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if pid_alive(int(payload["pid"])):
                return False
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            pass
        path.unlink(missing_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump({"job_id": job_id, "pid": os.getpid(), "claimed_at": datetime.now(timezone.utc).isoformat()}, handle)
        handle.write("\n")
    return True


def run_one(job: dict) -> Path:
    out = output_dir_for(job)
    run_robustness_suite(
        Path(job["run_dir"]),
        Path(job["protocol_dir"]),
        job["eval_split"],
        out,
        batch_size=16,
        checkpoint_names=BEST_CKPT,
    )
    return out


def _mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def aggregate() -> dict:
    by_group: dict[str, dict[str, list[dict]]] = {"multiclass": {}, "binary": {}}
    for job in collect_jobs():
        metrics_path = output_dir_for(job) / "robustness_metrics.json"
        if not metrics_path.exists():
            continue
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        for name, block in payload.get("conditions", {}).items():
            by_group[job["group"]].setdefault(name, []).append(block)
    summary: dict = {"n_jobs": {group: 0 for group in by_group}, "conditions": {}}
    for group, conditions in by_group.items():
        metric_key = "macro_f1" if group == "multiclass" else "accuracy"
        group_out = {}
        n_runs = 0
        for name, blocks in conditions.items():
            values = [float(block["metrics"][metric_key]) for block in blocks if block.get("metrics")]
            drops = [float(block.get("retention", {}).get(f"{metric_key}_drop_points", 0.0)) for block in blocks]
            rets = [float(block.get("retention", {}).get(f"{metric_key}_retention_percent", 100.0)) for block in blocks]
            mean, std = _mean_std(values)
            drop_mean, drop_std = _mean_std(drops)
            ret_mean, ret_std = _mean_std(rets)
            n_runs = max(n_runs, len(values))
            group_out[name] = {
                "metric": metric_key,
                "mean": mean,
                "std": std,
                "drop_mean": drop_mean,
                "drop_std": drop_std,
                "retention_mean": ret_mean,
                "retention_std": ret_std,
                "n": len(values),
            }
        summary["n_jobs"][group] = n_runs
        summary["conditions"][group] = group_out
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "E8_summary.json"
    path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def worker_loop() -> int:
    jobs = collect_jobs()
    remaining = [job for job in jobs if not is_complete(job)]
    print(f"E8 jobs={len(jobs)} remaining={len(remaining)} device={os.environ.get('CUDA_VISIBLE_DEVICES', 'cpu')}", flush=True)
    for job in remaining:
        if not try_claim(job["job_id"]):
            continue
        print(f"RUN {job['job_id']} source={Path(job['run_dir']).name}", flush=True)
        try:
            run_one(job)
            print(f"DONE {job['job_id']}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"FAILED {job['job_id']} {exc!r}", flush=True)
            (CLAIMS / f"{job['job_id']}.failed").write_text(repr(exc) + "\n", encoding="utf-8")
            return 1
    summary = aggregate()
    print(
        "E8 aggregate "
        f"multiclass_n={summary['n_jobs']['multiclass']} "
        f"binary_n={summary['n_jobs']['binary']}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    jobs = collect_jobs()
    if args.list:
        complete = sum(1 for job in jobs if is_complete(job))
        print(f"E8 {complete}/{len(jobs)} complete")
        for job in jobs:
            mark = "done" if is_complete(job) else "todo"
            print(f"  {mark} {job['job_id']}")
        return 0
    if args.aggregate_only:
        summary = aggregate()
        print(json.dumps(summary["n_jobs"], indent=2))
        return 0
    return worker_loop()


if __name__ == "__main__":
    raise SystemExit(main())
