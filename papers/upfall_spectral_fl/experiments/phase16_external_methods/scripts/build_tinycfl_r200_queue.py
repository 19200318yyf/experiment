#!/usr/bin/env python3
"""Build TinyCFL-only 200-round queue (A1 + A2) for fair 200-round main table."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

SEEDS = (42, 43, 44, 45, 46)
HEADER = (
    "job_id", "stage", "method", "method_paper", "task", "protocol_dir",
    "eval_split", "fold", "seed", "rounds", "local_epochs", "batch_size",
    "optimizer", "learning_rate", "clients_per_round", "selection_metric",
    "lr_schedule", "warmup_rounds", "inner_val_trial", "frontend_ckpt_dir",
)


def row(job_id: str, stage: str, seed: int, **extra: str) -> dict[str, str]:
    base = {
        "job_id": job_id,
        "stage": stage,
        "method": "tinycfl_full",
        "method_paper": "TinyCFL",
        "task": "multiclass",
        "protocol_dir": "protocol_dev_v2_fallpos",
        "eval_split": "val",
        "fold": "-1",
        "seed": str(seed),
        "rounds": "200",
        "local_epochs": "3",
        "batch_size": "4",
        "optimizer": "adam",
        "learning_rate": "0.001",
        "clients_per_round": "12",
        "selection_metric": "macro_f1",
        "lr_schedule": "constant",
        "warmup_rounds": "0",
        "inner_val_trial": "",
        "frontend_ckpt_dir": "",
    }
    base.update(extra)
    return base


def build() -> list[dict[str, str]]:
    jobs: list[dict[str, str]] = []
    for seed in SEEDS:
        jobs.append(row(f"A1_tinycfl_r200_s{seed}", "A1", seed))
    for fold in range(5):
        protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
        frontend = f"checkpoints/tinycfl_fold{fold}"
        for seed in SEEDS:
            jobs.append(row(
                f"A2_f{fold}_tinycfl_r200_s{seed}", "A2", seed,
                protocol_dir=protocol, eval_split="test", fold=str(fold),
                inner_val_trial="2", frontend_ckpt_dir=frontend,
            ))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "jobs")
    args = parser.parse_args()
    jobs = build()
    if len(jobs) != 30:
        raise SystemExit(f"expected 30 jobs, built {len(jobs)}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "queue_tinycfl_r200.txt"
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("# TinyCFL 200-round fair comparison (A1+A2)\n")
        writer = csv.DictWriter(handle, fieldnames=HEADER, delimiter="\t")
        writer.writeheader()
        writer.writerows(jobs)
    print(f"wrote {len(jobs)} jobs -> {path}")


if __name__ == "__main__":
    main()
