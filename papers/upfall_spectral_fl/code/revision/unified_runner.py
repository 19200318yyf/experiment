"""Unified-baseline runner for the reviewer-revision experiment suite.

All methods use the same fusion-model factory and sample representation. The
strict held-out protocol never evaluates its test set during optimization.
"""
from __future__ import annotations

import copy
import json
import pickle
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task
from fusion_models import build_fusion_model
from revision.federated_algorithms import (
    fedprox_penalty,
    normalized_weights,
    scaffold_client_control_update,
    scaffold_correct_gradients,
    scaffold_server_control_update,
    trainable_reference,
    weighted_average_state_dicts,
    zero_control,
)


METHODS = ("centralized", "local_only", "fedavg", "fedprox", "scaffold", "fedper")


@dataclass(frozen=True)
class RunnerConfig:
    method: str
    task: str
    variant: str
    protocol_dir: str
    eval_split: str
    seed: int
    rounds: int
    batch_size: int
    local_epochs: int
    learning_rate: float
    clients_per_round: int
    optimizer: str
    fedprox_mu: float
    run_profile: str
    spectral_num_segments: int = 4
    spectral_fft_length: int | None = None
    spectral_window: str = "rectangular"
    spectral_keep_dc: bool = True
    # Keep the historical default for Phase10, while Phase11/12 can request
    # Macro-F1 selection explicitly for the 11-class task.
    selection_metric: str = "accuracy"
    # Trial-held-out (same subjects, unseen trial) reuses eval_split=test but
    # the client IDs necessarily overlap.  Strict subject held-out keeps True.
    require_disjoint_clients: bool = True


class Phase10Dataset(Dataset):
    def __init__(self, samples: list[dict], label_key: str):
        self.samples = samples
        self.label_key = label_key

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        label = sample.get("binary_label_v2", sample.get("binary_label")) \
            if self.label_key == "binary_label" else sample[self.label_key]
        return (
            torch.as_tensor(sample["imu"], dtype=torch.float32),
            torch.as_tensor(sample["camera"], dtype=torch.float32),
            torch.tensor(int(label), dtype=torch.long),
            torch.tensor(int(sample["client_id"]), dtype=torch.long),
            str(sample.get("event_id", index)),
        )


def phase10_collate(batch):
    return (
        torch.stack([item[0] for item in batch]),
        torch.stack([item[1] for item in batch]),
        torch.stack([item[2] for item in batch]),
        torch.stack([item[3] for item in batch]),
        [item[4] for item in batch],
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_samples(protocol_dir: Path, split: str) -> list[dict]:
    path = protocol_dir / "proposed" / f"{split}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"missing protocol split: {path}")
    with path.open("rb") as handle:
        samples = pickle.load(handle)
    if not samples:
        raise ValueError(f"empty protocol split: {path}")
    return samples


def build_client_loaders(samples: list[dict], label_key: str, batch_size: int, shuffle: bool) -> dict[int, DataLoader]:
    grouped: dict[int, list[dict]] = {}
    for sample in samples:
        grouped.setdefault(int(sample["client_id"]), []).append(sample)
    return {
        client_id: DataLoader(
            Phase10Dataset(client_samples, label_key),
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=phase10_collate,
        )
        for client_id, client_samples in sorted(grouped.items())
    }


def make_optimizer(model: nn.Module, name: str, learning_rate: float) -> torch.optim.Optimizer:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if name == "adam":
        return torch.optim.Adam(parameters, lr=learning_rate)
    if name == "sgd":
        return torch.optim.SGD(parameters, lr=learning_rate)
    raise ValueError(f"unsupported optimizer: {name}")


def train_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    epochs: int,
    learning_rate: float,
    optimizer_name: str,
    fedprox_mu: float = 0.0,
    global_reference: dict[str, torch.Tensor] | None = None,
    server_control: dict[str, torch.Tensor] | None = None,
    client_control: dict[str, torch.Tensor] | None = None,
) -> int:
    optimizer = make_optimizer(model, optimizer_name, learning_rate)
    steps = 0
    model.train()
    for _ in range(epochs):
        for imu, camera, labels, _, _ in loader:
            imu = imu.to(device)
            camera = camera.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(imu, camera), labels)
            if fedprox_mu:
                if global_reference is None:
                    raise ValueError("FedProx requires a global reference")
                loss = loss + 0.5 * fedprox_mu * fedprox_penalty(model, global_reference)
            loss.backward()
            if server_control is not None or client_control is not None:
                if server_control is None or client_control is None:
                    raise ValueError("both SCAFFOLD controls are required")
                scaffold_correct_gradients(model, server_control, client_control)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            steps += 1
    return steps


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int, label_meta: dict) -> tuple[dict, list[dict]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[np.ndarray] = []
    predictions: list[dict] = []
    with torch.no_grad():
        for imu, camera, labels, clients, event_ids in loader:
            logits = model(imu.to(device), camera.to(device))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            predicted = logits.argmax(dim=1).cpu().tolist()
            truth = labels.tolist()
            y_true.extend(truth)
            y_pred.extend(predicted)
            probabilities.extend(probs)
            for event_id, client_id, target, output, prob in zip(
                event_ids, clients.tolist(), truth, predicted, probs.tolist()
            ):
                predictions.append({
                    "event_id": event_id,
                    "client_id": int(client_id),
                    "true_label": int(target),
                    "pred_label": int(output),
                    "probabilities": prob,
                })
    metrics = compute_metrics(
        y_true,
        y_pred,
        np.asarray(probabilities),
        num_classes=num_classes,
        label_meta=label_meta,
    )
    return metrics, predictions


def _state_bytes(state: dict[str, torch.Tensor]) -> int:
    return int(sum(value.numel() * value.element_size() for value in state.values()))


def _shared_keys(model: nn.Module) -> tuple[str, ...]:
    return tuple(key for key in model.state_dict() if not key.startswith("classifier."))


def _classifier_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items() if key.startswith("classifier.")}


def _load_partial_state(model: nn.Module, partial: dict[str, torch.Tensor]) -> None:
    state = model.state_dict()
    state.update(partial)
    model.load_state_dict(state)


def _aggregate_models(models: list[nn.Module], sample_counts: list[int]) -> dict[str, torch.Tensor]:
    states = [{key: value.detach().cpu() for key, value in model.state_dict().items()} for model in models]
    return weighted_average_state_dicts(states, normalized_weights(sample_counts))


def _evaluate_personalized(
    global_model: nn.Module,
    local_heads: dict[int, dict[str, torch.Tensor]],
    loaders: dict[int, DataLoader],
    device: torch.device,
    num_classes: int,
    label_meta: dict,
) -> tuple[dict, list[dict]]:
    all_predictions: list[dict] = []
    for client_id, loader in loaders.items():
        if client_id not in local_heads:
            raise ValueError(f"personalized evaluation has no head for client {client_id}")
        model = copy.deepcopy(global_model)
        _load_partial_state(model, local_heads[client_id])
        _, predictions = evaluate_model(model, loader, device, num_classes, label_meta)
        all_predictions.extend(predictions)
    all_predictions.sort(key=lambda item: item["event_id"])
    y_true = [item["true_label"] for item in all_predictions]
    y_pred = [item["pred_label"] for item in all_predictions]
    probabilities = np.asarray([item["probabilities"] for item in all_predictions])
    metrics = compute_metrics(y_true, y_pred, probabilities, num_classes=num_classes, label_meta=label_meta)
    return metrics, all_predictions


def run_unified_experiment(
    config: RunnerConfig,
    output_dir: Path,
    *,
    model_factory: Callable[[], nn.Module] | None = None,
    quiet: bool = False,
) -> dict:
    if config.method not in METHODS:
        raise ValueError(f"unsupported method: {config.method}")
    if config.eval_split == "test" and config.method in ("local_only", "fedper"):
        raise ValueError("Local-only and FedPer are undefined for zero-shot held-out test subjects")
    if config.method == "scaffold" and config.optimizer != "sgd":
        raise ValueError("SCAFFOLD uses SGD because its control update assumes a fixed local step size")

    if config.selection_metric not in {"accuracy", "macro_f1"}:
        raise ValueError("selection_metric must be accuracy or macro_f1")

    def selection_score(metrics: dict) -> float:
        key = "macro_f1" if config.selection_metric == "macro_f1" else "accuracy"
        return float(metrics.get(key, 0.0))

    set_seed(config.seed)
    task = resolve_task(config.task)
    num_classes = int(task["num_classes"])
    label_key = str(task["label_key"])
    label_meta = {key: value for key, value in task.items() if key != "num_classes"}
    protocol_dir = Path(config.protocol_dir)
    train_samples = load_samples(protocol_dir, "train")
    eval_samples = load_samples(protocol_dir, config.eval_split)
    train_client_ids = {int(sample["client_id"]) for sample in train_samples}
    eval_client_ids = {int(sample["client_id"]) for sample in eval_samples}
    if config.require_disjoint_clients and config.eval_split == "test" and train_client_ids & eval_client_ids:
        raise AssertionError(
            f"strict held-out protocol leaks client IDs: {sorted(train_client_ids & eval_client_ids)}"
        )
    train_loaders = build_client_loaders(train_samples, label_key, config.batch_size, shuffle=True)
    eval_loaders = build_client_loaders(eval_samples, label_key, config.batch_size, shuffle=False)
    eval_loader = DataLoader(
        Phase10Dataset(eval_samples, label_key),
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=phase10_collate,
    )
    train_loader = DataLoader(
        Phase10Dataset(train_samples, label_key),
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=phase10_collate,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    factory = model_factory or (lambda: build_fusion_model(
        config.variant,
        num_classes,
        spectral_options={
            "num_segments": config.spectral_num_segments,
            "spectral_fft_length": config.spectral_fft_length,
            "spectral_window": config.spectral_window,
            "spectral_keep_dc": config.spectral_keep_dc,
        },
    ))
    model = factory().to(device)
    initial_state = copy.deepcopy(model.state_dict())
    active_clients = sorted(train_loaders)
    random_generator = random.Random(config.seed)
    history: list[dict] = []
    communication = {"upload_bytes": 0, "download_bytes": 0}
    best_state: dict[str, torch.Tensor] | None = None
    best_score = -1.0
    best_round = config.rounds
    local_heads: dict[int, dict[str, torch.Tensor]] = {}
    best_local_heads: dict[int, dict[str, torch.Tensor]] | None = None

    if config.method == "centralized":
        optimizer = make_optimizer(model, config.optimizer, config.learning_rate)
        for round_index in range(config.rounds):
            model.train()
            for _ in range(config.local_epochs):
                for imu, camera, labels, _, _ in train_loader:
                    optimizer.zero_grad()
                    loss = F.cross_entropy(model(imu.to(device), camera.to(device)), labels.to(device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step()
            if config.eval_split == "val":
                metrics, _ = evaluate_model(model, eval_loader, device, num_classes, label_meta)
                score = selection_score(metrics)
                history.append({"round": round_index + 1, "val_accuracy": score})
                if score > best_score:
                    best_score = score
                    best_round = round_index + 1
                    best_state = copy.deepcopy(model.state_dict())

    elif config.method == "local_only":
        predictions: list[dict] = []
        local_models = {}
        for client_id, loader in train_loaders.items():
            local_model = factory().to(device)
            local_model.load_state_dict(initial_state)
            train_model(
                local_model,
                loader,
                device,
                epochs=config.rounds * config.local_epochs,
                learning_rate=config.learning_rate,
                optimizer_name=config.optimizer,
            )
            local_models[client_id] = local_model
            if client_id in eval_loaders:
                _, client_predictions = evaluate_model(
                    local_model, eval_loaders[client_id], device, num_classes, label_meta
                )
                predictions.extend(client_predictions)
        predictions.sort(key=lambda item: item["event_id"])
        metrics = compute_metrics(
            [item["true_label"] for item in predictions],
            [item["pred_label"] for item in predictions],
            np.asarray([item["probabilities"] for item in predictions]),
            num_classes=num_classes,
            label_meta=label_meta,
        )
        return _save_result(config, output_dir, metrics, predictions, history, communication, None, None)

    else:
        server_control = zero_control(model) if config.method == "scaffold" else None
        client_controls = {
            client_id: zero_control(model) for client_id in active_clients
        } if config.method == "scaffold" else None
        if config.method == "fedper":
            local_heads = {client_id: _classifier_state(model) for client_id in active_clients}
        shared_keys = _shared_keys(model)

        for round_index in range(config.rounds):
            picked = random_generator.sample(
                active_clients, min(config.clients_per_round, len(active_clients))
            )
            global_parameters = trainable_reference(model)
            local_models: list[nn.Module] = []
            sample_counts: list[int] = []
            control_deltas = []
            for client_id in picked:
                local_model = copy.deepcopy(model)
                if config.method == "fedper":
                    _load_partial_state(local_model, local_heads[client_id])
                steps = train_model(
                    local_model,
                    train_loaders[client_id],
                    device,
                    epochs=config.local_epochs,
                    learning_rate=config.learning_rate,
                    optimizer_name=config.optimizer,
                    fedprox_mu=config.fedprox_mu if config.method == "fedprox" else 0.0,
                    global_reference=global_parameters if config.method == "fedprox" else None,
                    server_control=server_control if config.method == "scaffold" else None,
                    client_control=client_controls[client_id] if config.method == "scaffold" else None,
                )
                if config.method == "scaffold":
                    new_control, delta = scaffold_client_control_update(
                        global_parameters,
                        local_model,
                        server_control,
                        client_controls[client_id],
                        local_steps=steps,
                        learning_rate=config.learning_rate,
                    )
                    client_controls[client_id] = new_control
                    control_deltas.append(delta)
                if config.method == "fedper":
                    local_heads[client_id] = _classifier_state(local_model)
                local_models.append(local_model)
                sample_counts.append(len(train_loaders[client_id].dataset))

            weights = normalized_weights(sample_counts)
            if config.method == "fedper":
                states = [
                    {key: local.state_dict()[key].detach().cpu() for key in shared_keys}
                    for local in local_models
                ]
                _load_partial_state(model, weighted_average_state_dicts(states, weights))
                shared_state = {key: model.state_dict()[key] for key in shared_keys}
                communication["download_bytes"] += _state_bytes(shared_state) * len(picked)
                communication["upload_bytes"] += _state_bytes(shared_state) * len(picked)
            else:
                model.load_state_dict(_aggregate_models(local_models, sample_counts))
                model_bytes = _state_bytes(model.state_dict())
                communication["download_bytes"] += model_bytes * len(picked)
                communication["upload_bytes"] += model_bytes * len(picked)

            if config.method == "scaffold":
                server_control = scaffold_server_control_update(
                    server_control,
                    control_deltas,
                    weights,
                    participation_fraction=len(picked) / len(active_clients),
                )
                control_bytes = _state_bytes(server_control)
                communication["download_bytes"] += control_bytes * len(picked)
                communication["upload_bytes"] += control_bytes * len(picked)

            if config.eval_split == "val":
                if config.method == "fedper":
                    metrics, _ = _evaluate_personalized(
                        model, local_heads, eval_loaders, device, num_classes, label_meta
                    )
                else:
                    metrics, _ = evaluate_model(model, eval_loader, device, num_classes, label_meta)
                score = selection_score(metrics)
                history.append({
                    "round": round_index + 1,
                    "val_accuracy": float(metrics.get("accuracy", 0.0)),
                    "val_macro_f1": float(metrics.get("macro_f1", 0.0)),
                    "selection_score": score,
                    "picked_clients": picked,
                })
                if score > best_score:
                    best_score = score
                    best_round = round_index + 1
                    best_state = copy.deepcopy(model.state_dict())
                    if config.method == "fedper":
                        best_local_heads = copy.deepcopy(local_heads)
            if not quiet:
                print(f"[{config.method}] round={round_index + 1}/{config.rounds}")

    # Preserve the actual final-round state before loading a selected
    # participating-client checkpoint.  Strict held-out evaluation uses this
    # final state directly and never selects on test performance.
    round_end_checkpoint = copy.deepcopy(model.state_dict())
    if config.eval_split == "val" and best_state is not None:
        model.load_state_dict(best_state)
        if config.method == "fedper" and best_local_heads is not None:
            local_heads = best_local_heads
    if config.method == "fedper":
        metrics, predictions = _evaluate_personalized(
            model, local_heads, eval_loaders, device, num_classes, label_meta
        )
    else:
        metrics, predictions = evaluate_model(model, eval_loader, device, num_classes, label_meta)
    checkpoint = model.state_dict()
    return _save_result(
        config,
        output_dir,
        metrics,
        predictions,
        history,
        communication,
        checkpoint,
        best_round if config.eval_split == "val" else config.rounds,
        round_end_checkpoint,
    )


def _save_result(
    config: RunnerConfig,
    output_dir: Path,
    metrics: dict,
    predictions: list[dict],
    history: list[dict],
    communication: dict,
    checkpoint: dict[str, torch.Tensor] | None,
    best_round: int | None,
    round_end_checkpoint: dict[str, torch.Tensor] | None = None,
) -> dict:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = (
        f"{timestamp}_{config.method}_{config.variant}_{config.task}_"
        f"s{config.seed}_{config.run_profile}"
    )
    run_dir = output_dir / tag
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "method": config.method,
        "variant": config.variant,
        "task": config.task,
        "eval_protocol": config.run_profile,
        "seed": config.seed,
        "best_round": best_round,
        f"{config.eval_split}_metrics": metrics,
        "communication": {
            **communication,
            "total_bytes": communication["upload_bytes"] + communication["download_bytes"],
        },
        "round_history": history,
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (run_dir / f"{config.eval_split}_predictions.json").write_text(
        json.dumps(predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if checkpoint is not None:
        torch.save(checkpoint, run_dir / "model.pt")
    if round_end_checkpoint is not None:
        torch.save(round_end_checkpoint, run_dir / f"round{config.rounds}_checkpoint.pt")
    return {"run_dir": str(run_dir), "result": result}
