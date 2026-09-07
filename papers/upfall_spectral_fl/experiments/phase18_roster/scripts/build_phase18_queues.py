#!/usr/bin/env python3
"""Build Phase18 queues: B2 11-class P3 then B1 binary for TinyCFL / FedMM / FL-FD."""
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
PAPER = {
    "tinycfl_full": "TinyCFL",
    "fedmm_attn": "FedMultimodal-Attention",
    "flfd": "FL-FD",
}
P3 = "protocol_final_v2_fallpos"


def row(job_id: str, stage: str, method: str, seed: int, **extra: str) -> dict[str, str]:
    base = {
        "job_id": job_id,
        "stage": stage,
        "method": method,
        "method_paper": PAPER[method],
        "task": "multiclass",
        "protocol_dir": "protocol_dev_v2_fallpos",
        "eval_split": "val",
        "fold": "-1",
        "seed": str(seed),
        "rounds": "200",
        "local_epochs": "3",
        "batch_size": "4",
        "optimizer": "adam",
        "learning_rate": "0.0005",
        "clients_per_round": "12",
        "selection_metric": "macro_f1",
        "lr_schedule": "cosine",
        "warmup_rounds": "5",
        "inner_val_trial": "",
        "frontend_ckpt_dir": "",
    }
    if method == "tinycfl_full":
        base.update(learning_rate="0.001", lr_schedule="constant", warmup_rounds="0")
    elif method == "flfd":
        base.update(optimizer="sgd", learning_rate="0.001", lr_schedule="constant", warmup_rounds="0")
    base.update(extra)
    return base


def p3_rows(task: str, selection: str) -> list[dict[str, str]]:
    tag = "multiclass" if task == "multiclass" else "binary"
    batch = "B2" if task == "multiclass" else "B1"
    jobs: list[dict[str, str]] = []
    for method, short in (("fedmm_attn", "FedMM"), ("flfd", "FLFD"), ("tinycfl_full", "TinyCFL")):
        frontend = "checkpoints/tinycfl_p3" if method == "tinycfl_full" else ""
        if method == "tinycfl_full" and task == "binary":
            frontend = "checkpoints/tinycfl_p3_binary"
        for seed in SEEDS:
            jobs.append(row(
                f"{batch}_P3_{short}_{tag}_s{seed}",
                "P3",
                method,
                seed,
                task=task,
                protocol_dir=P3,
                eval_split="test",
                selection_metric=selection,
                inner_val_trial="2",
                frontend_ckpt_dir=frontend,
            ))
    return jobs


def binary_p1_p2() -> list[dict[str, str]]:
    jobs: list[dict[str, str]] = []
    for method, short in (("tinycfl_full", "TinyCFL"), ("fedmm_attn", "FedMM")):
        for seed in SEEDS:
            jobs.append(row(
                f"B1_P1_{short}_binary_s{seed}",
                "P1",
                method,
                seed,
                task="binary",
                selection_metric="accuracy",
            ))
    for fold in range(5):
        protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
        for method, short in (("fedmm_attn", "FedMM"), ("flfd", "FLFD"), ("tinycfl_full", "TinyCFL")):
            frontend = f"checkpoints/tinycfl_fold{fold}_binary" if method == "tinycfl_full" else ""
            for seed in SEEDS:
                jobs.append(row(
                    f"B1_P2_f{fold}_{short}_binary_s{seed}",
                    "P2",
                    method,
                    seed,
                    task="binary",
                    protocol_dir=protocol,
                    eval_split="test",
                    fold=str(fold),
                    selection_metric="accuracy",
                    inner_val_trial="2",
                    frontend_ckpt_dir=frontend,
                ))
    return jobs


def write_queue(path: Path, jobs: list[dict[str, str]], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(f"# {title}\n")
        writer = csv.DictWriter(handle, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(jobs)
    print(f"wrote {len(jobs)} jobs -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "jobs")
    args = parser.parse_args()
    b2 = p3_rows("multiclass", "macro_f1")
    b1 = binary_p1_p2() + p3_rows("binary", "accuracy")
    if len(b2) != 15:
        raise SystemExit(f"expected 15 B2 jobs, built {len(b2)}")
    if len(b1) != 100:
        raise SystemExit(f"expected 100 B1 jobs, built {len(b1)}")
    write_queue(args.output_dir / "queue_B2_trial3_A.txt", b2, "Phase18 B2: TinyCFL/FedMM/FL-FD 11-class P3")
    write_queue(args.output_dir / "queue_B1_binary_A.txt", b1, "Phase18 B1: TinyCFL/FedMM/FL-FD binary P1/P2/P3")
    write_queue(
        args.output_dir / "queue_priority.txt",
        b2 + b1,
        "Phase18 priority: B2 11-class P3 then B1 binary (115 jobs)",
    )


if __name__ == "__main__":
    main()
