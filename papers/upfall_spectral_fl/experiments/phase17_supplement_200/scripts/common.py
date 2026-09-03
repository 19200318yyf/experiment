#!/usr/bin/env python3
"""Shared paths and queue helpers for Phase17 supplement runs."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
DATA = REPO / "papers" / "upfall_spectral_fl" / "data"
PHASE15 = REPO / "papers" / "upfall_spectral_fl" / "experiments" / "phase15_macsf_o2_locked"

SEEDS = (42, 43, 44, 45, 46)

HEADER = (
    "job_id", "experiment", "stage", "fed_method", "method_internal", "method_paper",
    "task", "protocol_dir", "eval_split", "fold", "seed", "rounds", "local_epochs",
    "batch_size", "optimizer", "learning_rate", "num_clients", "clients_per_round",
    "selection_metric", "require_disjoint_clients", "num_segments", "fft_length",
    "window", "keep_dc", "lr_schedule", "warmup_rounds", "min_learning_rate",
    "weight_decay", "fedprox_mu", "inner_val_trial",
)


def setup_import_paths() -> None:
    for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed"):
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def optional_int(value: str) -> int | None:
    text = (value or "").strip()
    return int(text) if text else None


def o2_row(
    job_id: str,
    experiment: str,
    stage: str,
    variant: str,
    paper: str,
    seed: int,
    *,
    task: str = "multiclass",
    protocol: str = "protocol_dev_v2_fallpos",
    eval_split: str = "val",
    fold: int = -1,
    fed_method: str = "fedavg",
    num_clients: int = 15,
    clients_per_round: int = 12,
    require_disjoint: int = 1,
    inner_val_trial: int | None = None,
    selection_metric: str = "macro_f1",
    num_segments: int = 4,
    fft_length: int | None = None,
    window: str = "rectangular",
    keep_dc: bool = True,
    fedprox_mu: float = 0.0,
) -> dict[str, str]:
    return {
        "job_id": job_id,
        "experiment": experiment,
        "stage": stage,
        "fed_method": fed_method,
        "method_internal": variant,
        "method_paper": paper,
        "task": task,
        "protocol_dir": protocol,
        "eval_split": eval_split,
        "fold": str(fold),
        "seed": str(seed),
        "rounds": "200",
        "local_epochs": "3",
        "batch_size": "4",
        "optimizer": "adam",
        "learning_rate": "0.0005",
        "num_clients": str(num_clients),
        "clients_per_round": str(clients_per_round),
        "selection_metric": selection_metric,
        "require_disjoint_clients": str(require_disjoint),
        "num_segments": str(num_segments),
        "fft_length": "" if fft_length is None else str(fft_length),
        "window": window,
        "keep_dc": "1" if keep_dc else "0",
        "lr_schedule": "cosine",
        "warmup_rounds": "5",
        "min_learning_rate": "1e-5",
        "weight_decay": "0",
        "fedprox_mu": str(fedprox_mu),
        "inner_val_trial": "" if inner_val_trial is None else str(inner_val_trial),
    }


def write_queue(path: Path, rows: list[dict[str, str]], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        handle.write(f"# {title}\n")
        writer = csv.DictWriter(handle, fieldnames=HEADER, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
