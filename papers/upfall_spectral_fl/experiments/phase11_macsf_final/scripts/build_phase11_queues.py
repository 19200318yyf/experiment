#!/usr/bin/env python3
"""Generate the immutable Phase11 MACSF training queues.

The generated TSV files contain only experiment specifications.  They never
contain results and are safe to regenerate before a release is uploaded.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


SEEDS = (42, 43, 44, 45, 46)
HEADER = (
    "job_id", "stage", "method_internal", "method_paper", "task",
    "protocol_dir", "eval_split", "fold", "seed", "rounds", "local_epochs",
    "batch_size", "optimizer", "learning_rate", "num_clients",
    "clients_per_round", "checkpoint_rule", "num_segments", "fft_length",
    "window", "keep_dc",
)


def row(
    job_id: str, stage: str, task: str, protocol: str, split: str, seed: int,
    *, fold: int = -1, rounds: int = 50, num_segments: int = 4,
    fft_length: int | None = None, window: str = "rectangular",
    keep_dc: bool = True, method: str = "fedavg", variant: str = "A4PL",
    lr: float = 0.001, checkpoint_rule: str = "round50",
) -> dict[str, str]:
    return {
        "job_id": job_id,
        "stage": stage,
        "method_internal": variant,
        "method_paper": "MACSF",
        "task": task,
        "protocol_dir": protocol,
        "eval_split": split,
        "fold": str(fold),
        "seed": str(seed),
        "rounds": str(rounds),
        "local_epochs": "3",
        "batch_size": "4",
        "optimizer": "adam",
        "learning_rate": str(lr),
        "num_clients": "15",
        "clients_per_round": "12",
        "checkpoint_rule": checkpoint_rule,
        "num_segments": str(num_segments),
        "fft_length": "" if fft_length is None else str(fft_length),
        "window": window,
        "keep_dc": "1" if keep_dc else "0",
    }


def make_queues() -> dict[str, list[dict[str, str]]]:
    queues: dict[str, list[dict[str, str]]] = {name: [] for name in (
        "queue_smoke.txt", "queue_e1_participating.txt",
        "queue_e2b_baseline_if_needed.txt", "queue_e2_strict_heldout.txt",
        "queue_e4_ablation.txt", "queue_e5_sensitivity.txt",
        "queue_e6_robustness.txt", "queue_all_resolved.txt",
    )}
    smoke = []
    for task in ("binary", "multiclass"):
        smoke.append(row(f"SMOKE_{task}", "SMOKE", task, "protocol_dev_v2_fallpos", "val", 42, rounds=2, checkpoint_rule="round2"))
    queues["queue_smoke.txt"] = smoke

    e1 = []
    for task in ("binary", "multiclass"):
        for seed in SEEDS:
            e1.append(row(
                f"E1_{task}_s{seed}", "E1", task, "protocol_dev_v2_fallpos", "val", seed,
                checkpoint_rule="best_validation_and_round50_saved",
            ))
    queues["queue_e1_participating.txt"] = e1

    e2 = []
    for fold in range(5):
        for task in ("binary", "multiclass"):
            for seed in SEEDS:
                protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
                e2.append(row(f"E2_f{fold}_{task}_s{seed}", "E2", task, protocol, "test", seed, fold=fold))
    queues["queue_e2_strict_heldout.txt"] = e2

    # E2B is deliberately empty until the cloud preflight proves that the
    # reused temporal-gate evidence is not protocol-compatible.
    queues["queue_e2b_baseline_if_needed.txt"] = []

    e4 = []
    for variant, label in (("A4PLU", "unnormalized"), ("A4PLR", "real_only")):
        for seed in SEEDS:
            e4.append(row(
                f"E4_{label}_multiclass_s{seed}", "E4", "multiclass",
                "protocol_dev_v2_fallpos", "val", seed, variant=variant,
                checkpoint_rule="best_validation_and_round50_saved",
            ))
    queues["queue_e4_ablation.txt"] = e4

    e5 = []
    settings = (
        ("segments1", 1, None, "rectangular", True),
        ("segments2", 2, None, "rectangular", True),
        ("segments8", 8, None, "rectangular", True),
        ("fft16", 4, 16, "rectangular", True),
        ("fft32", 4, 32, "rectangular", True),
        ("hann", 4, None, "hann", True),
        ("hamming", 4, None, "hamming", True),
        ("dropdc", 4, None, "rectangular", False),
    )
    for label, segments, fft, window, keep_dc in settings:
        for seed in SEEDS:
            e5.append(row(
                f"E5_{label}_multiclass_s{seed}", "E5", "multiclass",
                "protocol_dev_v2_fallpos", "val", seed,
                num_segments=segments, fft_length=fft, window=window,
                keep_dc=keep_dc,
                checkpoint_rule="best_validation_and_round50_saved",
            ))
    queues["queue_e5_sensitivity.txt"] = e5

    # E6 is inference-only and is populated by evaluate_robustness.py after
    # E1/E2 checkpoints are complete.  It intentionally has no training rows.
    queues["queue_e6_robustness.txt"] = []
    queues["queue_all_resolved.txt"] = e1 + e2 + e4 + e5
    return queues


def write_queue(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write("# Phase11 queue; generated by build_phase11_queues.py\n")
        writer = csv.DictWriter(handle, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "jobs")
    args = parser.parse_args()
    queues = make_queues()
    for name, rows in queues.items():
        write_queue(args.output_dir / name, rows)
        print(f"{name}: {len(rows)} jobs")
    registry_path = args.output_dir.parent / "manifests" / "experiment_registry.csv"
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_fields = (
        "experiment_id", "stage", "experiment_group", "method_internal", "method_paper",
        "task", "protocol", "fold", "seed", "rounds", "local_epochs", "batch_size",
        "optimizer", "lr", "num_clients", "clients_per_round", "checkpoint_rule",
        "config_hash", "git_commit", "dataset_hash", "split_hash", "run_dir", "status",
        "start_time", "end_time", "notes",
    )
    all_rows = queues["queue_all_resolved.txt"]
    with registry_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=registry_fields, lineterminator="\n")
        writer.writeheader()
        for item in all_rows:
            writer.writerow({
                "experiment_id": item["job_id"], "stage": item["stage"],
                "experiment_group": item["stage"], "method_internal": item["method_internal"],
                "method_paper": item["method_paper"], "task": item["task"],
                "protocol": item["protocol_dir"], "fold": item["fold"], "seed": item["seed"],
                "rounds": item["rounds"], "local_epochs": item["local_epochs"],
                "batch_size": item["batch_size"], "optimizer": item["optimizer"],
                "lr": item["learning_rate"], "num_clients": item["num_clients"],
                "clients_per_round": item["clients_per_round"],
                "checkpoint_rule": item["checkpoint_rule"], "status": "PENDING",
            })
    print(f"experiment_registry.csv: {len(all_rows)} jobs")


if __name__ == "__main__":
    main()
