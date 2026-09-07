#!/usr/bin/env python3
"""Execute one Phase17 supplement job via unified_runner."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from common import DATA, PHASE, optional_int, setup_import_paths

setup_import_paths()
from revision.unified_runner import RunnerConfig, run_unified_experiment  # noqa: E402


def parse_row(path: Path, job_id: str) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")]
    matches = [row for row in rows if row["job_id"] == job_id]
    if len(matches) != 1:
        raise ValueError(f"expected one row for {job_id}, found {len(matches)}")
    return matches[0]


def config_from_row(row: dict[str, str]) -> RunnerConfig:
    fft = optional_int(row.get("fft_length", ""))
    inner_val = optional_int(row.get("inner_val_trial", ""))
    return RunnerConfig(
        method=row["fed_method"],
        task=row["task"],
        variant=row["method_internal"],
        protocol_dir=str(DATA / row["protocol_dir"]),
        eval_split=row["eval_split"],
        seed=int(row["seed"]),
        rounds=int(row["rounds"]),
        batch_size=int(row["batch_size"]),
        local_epochs=int(row["local_epochs"]),
        learning_rate=float(row["learning_rate"]),
        clients_per_round=int(row["clients_per_round"]),
        optimizer=row["optimizer"],
        fedprox_mu=float(row.get("fedprox_mu") or 0.0),
        run_profile=f"phase19_{row['job_id']}",
        spectral_num_segments=int(row["num_segments"]),
        spectral_fft_length=fft,
        spectral_window=row["window"],
        spectral_keep_dc=bool(int(row["keep_dc"])),
        selection_metric=row["selection_metric"],
        require_disjoint_clients=bool(int(row["require_disjoint_clients"])),
        lr_schedule=row["lr_schedule"],
        warmup_rounds=int(row["warmup_rounds"]),
        min_learning_rate=float(row["min_learning_rate"]),
        weight_decay=float(row["weight_decay"]),
        spectral_zero_init=False,
        spectral_alpha_warmup_rounds=0,
        spectral_learnable_alpha=False,
        spectral_alpha_init=0.1,
        spectral_lr_mult=1.0,
        inner_val_trial=inner_val,
    )


def run(row: dict[str, str], output_dir: Path, quiet: bool) -> Path:
    outcome = run_unified_experiment(config_from_row(row), output_dir, quiet=quiet)
    run_dir = Path(outcome["run_dir"])
    payload = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    payload.update({
        "experiment_id": row["job_id"],
        "experiment": row["experiment"],
        "stage": row["stage"],
        "method_paper": row["method_paper"],
        "fold": int(row["fold"]),
    })
    (run_dir / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    done = {
        "status": "DONE",
        "job_id": row["job_id"],
        "experiment": row["experiment"],
        "stage": row["stage"],
        "variant": row["method_internal"],
        "seed": int(row["seed"]),
        "fold": int(row["fold"]),
        "best_round": payload.get("best_round"),
        "config": row,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    done_path = run_dir / "DONE.json"
    if done_path.exists():
        existing = json.loads(done_path.read_text(encoding="utf-8"))
        existing.update(done)
        done = existing
    done_path.write_text(json.dumps(done, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=PHASE / "runs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_dir = run(parse_row(args.queue, args.job_id), args.output_dir, args.quiet)
    print(f"DONE {run_dir}")


if __name__ == "__main__":
    main()
