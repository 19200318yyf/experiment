#!/usr/bin/env python3
"""FedAvg runner with inner Trial2 selection and optional cosine schedule."""
from __future__ import annotations

import copy
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader

from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task
from baselines.models_fed import FedAvgAttention, FedAvgMultimodal
from baselines.protocol_utils import cosine_learning_rate, split_inner_val
from baselines.train_federated import (
    V2Dataset,
    build_client_loaders,
    collate,
    evaluate,
    fedavg_round,
    load_v2_samples,
    local_train,
    set_seed,
)


MODEL_FACTORIES: dict[str, Callable[[int], nn.Module]] = {
    "fedmm_attn": lambda n: FedAvgAttention(num_classes=n),
    "fedavg_concat": lambda n: FedAvgMultimodal(num_classes=n),
}


def run_protocol_fedavg(
    method: str,
    protocol_dir: Path,
    *,
    task: str = "multiclass",
    seed: int = 42,
    rounds: int = 200,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.0005,
    clients_per_round: int = 12,
    num_clients: int = 15,
    eval_split: str = "val",
    selection_metric: str = "macro_f1",
    inner_val_trial: int | None = None,
    lr_schedule: str = "cosine",
    warmup_rounds: int = 5,
    min_learning_rate: float = 1e-5,
    output_dir: Path | None = None,
    run_profile: str | None = None,
    quiet: bool = False,
) -> dict:
    if method not in MODEL_FACTORIES:
        raise ValueError(f"unsupported method: {method}")
    cfg = resolve_task(task)
    num_classes = int(cfg["num_classes"])
    label_key = str(cfg["label_key"])
    label_meta = {key: value for key, value in cfg.items() if key != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_samples = load_v2_samples(protocol_dir, "train")
    eval_samples = load_v2_samples(protocol_dir, eval_split)
    if not train_samples or not eval_samples:
        raise FileNotFoundError(f"missing {eval_split} or train in {protocol_dir}")
    select_samples: list[dict] | None
    if inner_val_trial is not None:
        train_samples, select_samples = split_inner_val(train_samples, int(inner_val_trial))
    elif eval_split == "val":
        select_samples = eval_samples
    else:
        select_samples = None

    client_loaders = build_client_loaders(train_samples, num_clients, batch_size, label_key)
    select_loader = (
        DataLoader(V2Dataset(select_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate)
        if select_samples is not None else None
    )
    eval_loader = DataLoader(
        V2Dataset(eval_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate
    )
    active = [index for index, loader in enumerate(client_loaders) if loader is not None]
    model = MODEL_FACTORIES[method](num_classes).to(device)
    history = []
    best_score, best_state, best_round = -1.0, None, rounds
    generator = random.Random(seed)
    comm = {"upload_bytes": 0, "download_bytes": 0}

    def scheduled_lr(round_index: int) -> float:
        if lr_schedule == "cosine":
            return cosine_learning_rate(lr, round_index, rounds, warmup_rounds, min_learning_rate)
        return lr

    dummy_comm = _ByteComm(comm)
    for round_index in range(rounds):
        round_lr = scheduled_lr(round_index)
        picked = generator.sample(active, min(clients_per_round, len(active)))
        model = _fedavg_round(model, client_loaders, picked, device, local_epochs, round_lr, dummy_comm)
        if select_loader is not None:
            metrics = evaluate(model, select_loader, device, num_classes, label_meta)
            score = float(metrics.get(selection_metric, metrics.get("accuracy", 0.0)))
            history.append({
                "round": round_index + 1,
                "val_accuracy": float(metrics.get("accuracy", 0.0)),
                "val_macro_f1": float(metrics.get("macro_f1", 0.0)),
                "selection_score": score,
                "learning_rate": round_lr,
            })
            if score > best_score:
                best_score = score
                best_round = round_index + 1
                best_state = copy.deepcopy(model.state_dict())
        if not quiet:
            print(f"[{method}] round={round_index + 1}/{rounds} lr={round_lr:.6g}")

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate(model, eval_loader, device, num_classes, label_meta)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    profile = run_profile or method
    run_dir = Path(output_dir) / f"{stamp}_{method}_{task}_s{seed}_{profile}"
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "method": method,
        "task": task,
        "seed": seed,
        "best_round": best_round if select_loader is not None else rounds,
        f"{eval_split}_metrics": final_metrics,
        "round_history": history,
        "communication": comm,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (run_dir / "run_config.json").write_text(
        json.dumps({
            "method": method, "task": task, "seed": seed, "rounds": rounds,
            "learning_rate": lr, "lr_schedule": lr_schedule, "warmup_rounds": warmup_rounds,
            "local_epochs": local_epochs, "batch_size": batch_size,
            "clients_per_round": clients_per_round, "eval_split": eval_split,
            "inner_val_trial": inner_val_trial, "selection_metric": selection_metric,
            "protocol_dir": str(protocol_dir),
        }, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    torch.save(model.state_dict(), run_dir / "model.pt")
    return {"run_dir": str(run_dir), "result": result}


class _ByteComm:
    def __init__(self, bucket: dict):
        self.bucket = bucket

    def add_download(self, state, multiplier: int = 1) -> None:
        self.bucket["download_bytes"] += _state_bytes(state) * multiplier

    def add_upload(self, state) -> None:
        self.bucket["upload_bytes"] += _state_bytes(state)


def _state_bytes(state) -> int:
    total = 0
    for value in state.values():
        if torch.is_tensor(value):
            total += int(value.numel() * value.element_size())
    return total


def _fedavg_round(model, client_loaders, picked, device, local_epochs, lr, comm):
    return fedavg_round(model, client_loaders, picked, device, local_epochs, lr, comm)
