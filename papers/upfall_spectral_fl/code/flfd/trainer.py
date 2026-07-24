"""FL-FD 训练：Centralized / FedAvg / FedProx；Val 选 best，final 保留最后一轮。"""
from __future__ import annotations

import copy
import random
import sys
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

CODE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = CODE_DIR.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from fed_aggregate import fedavg_aggregate
from model import FLFDCNN, ImageDataset

Algorithm = Literal["centralized", "fedavg", "fedprox"]


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def samples_to_client_loaders(
    train_samples: list,
    val_samples: list,
    label_key: str,
    batch_size: int,
    all_client_ids: list[int],
) -> tuple[list[DataLoader | None], DataLoader | None]:
    by_client_train: dict[int, list] = {i: [] for i in range(len(all_client_ids))}
    for s in train_samples:
        by_client_train[s["client_id"]].append(s)
    client_loaders = []
    for cid in range(len(all_client_ids)):
        samples = by_client_train[cid]
        if samples:
            ds = ImageDataset(samples, label_key)
            client_loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=True))
        else:
            client_loaders.append(None)
    val_loader = None
    if val_samples:
        val_loader = DataLoader(ImageDataset(val_samples, label_key), batch_size=batch_size, shuffle=False)
    return client_loaders, val_loader


def evaluate(model: nn.Module, loader: DataLoader | None, device: torch.device) -> dict:
    if loader is None:
        return {"accuracy": 0.0, "loss": 0.0, "n": 0}
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            pred = logits.argmax(dim=1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
    acc = 100.0 * correct / max(total, 1)
    return {"accuracy": acc, "loss": loss_sum / max(total, 1), "n": total}


def _local_train_epochs(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    local_epochs: int,
    global_state: dict | None = None,
    fedprox_mu: float = 0.0,
):
    model.train()
    for _ in range(local_epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x), y)
            if fedprox_mu > 0 and global_state is not None:
                prox = sum(
                    ((p - global_state[n]) ** 2).sum()
                    for n, p in model.named_parameters()
                )
                loss = loss + (fedprox_mu / 2.0) * prox
            loss.backward()
            optimizer.step()


def _select_best_or_last(
    model: nn.Module,
    val_loader: DataLoader | None,
    use_val: bool,
    best_acc: float,
    best_state: dict | None,
    best_round: int,
    round_idx: int,
    val_metrics: dict,
) -> tuple[float, dict | None, int]:
    if use_val and val_metrics["accuracy"] > best_acc:
        return val_metrics["accuracy"], copy.deepcopy(model.state_dict()), round_idx + 1
    return best_acc, best_state, best_round


def train_centralized(
    train_loaders: list[DataLoader | None],
    val_loader: DataLoader | None,
    num_classes: int,
    rounds: int,
    local_epochs: int,
    lr: float,
    momentum: float,
    norm_type: str,
    device: torch.device,
    verbose: bool = True,
) -> tuple[nn.Module, float, int]:
    datasets = [ld.dataset for ld in train_loaders if ld is not None]
    if not datasets:
        raise RuntimeError("无训练数据")
    train_loader = DataLoader(ConcatDataset(datasets), batch_size=train_loaders[0].batch_size, shuffle=True)
    model = FLFDCNN(num_classes, norm_type).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    use_val = val_loader is not None
    best_acc = -1.0
    best_state = None
    best_round = rounds if not use_val else 0

    for r in range(rounds):
        _local_train_epochs(model, train_loader, optimizer, device, local_epochs)
        val_metrics = evaluate(model, val_loader, device) if use_val else {}
        if verbose and use_val:
            print(f"[centralized] round {r+1}/{rounds} val_acc={val_metrics['accuracy']:.4f}")
        best_acc, best_state, best_round = _select_best_or_last(
            model, val_loader, use_val, best_acc, best_state, best_round, r, val_metrics
        )

    if use_val and best_state is not None:
        model.load_state_dict(best_state)
    return model, best_acc if use_val else 0.0, best_round


def train_federated(
    train_loaders: list[DataLoader | None],
    val_loader: DataLoader | None,
    num_classes: int,
    rounds: int,
    local_epochs: int,
    lr: float,
    momentum: float,
    clients_per_round: int,
    algorithm: Algorithm,
    norm_type: str,
    device: torch.device,
    fedprox_mu: float = 0.01,
    verbose: bool = True,
) -> tuple[nn.Module, float, int]:
    active = [i for i, ld in enumerate(train_loaders) if ld is not None]
    if not active:
        raise RuntimeError("无联邦客户端训练数据")

    global_model = FLFDCNN(num_classes, norm_type).to(device)
    use_val = val_loader is not None
    best_acc = -1.0
    best_state = None
    best_round = rounds if not use_val else 0

    for r in range(rounds):
        k = min(clients_per_round, len(active))
        picked = random.sample(active, k)
        selected = [(cid, len(train_loaders[cid].dataset)) for cid in picked]
        total_samples = sum(ns for _, ns in selected)

        global_state = {n: p.detach().clone() for n, p in global_model.named_parameters()}
        local_models = []
        sample_counts = []

        for cid, n_samples in selected:
            local_model = copy.deepcopy(global_model)
            loader = train_loaders[cid]
            optimizer = torch.optim.SGD(local_model.parameters(), lr=lr, momentum=momentum)
            mu = fedprox_mu if algorithm == "fedprox" else 0.0
            _local_train_epochs(
                local_model, loader, optimizer, device, local_epochs,
                global_state=global_state, fedprox_mu=mu,
            )
            local_models.append(local_model)
            sample_counts.append(n_samples)

        fedavg_aggregate(global_model, local_models, sample_counts)

        if verbose and use_val:
            val_metrics = evaluate(global_model, val_loader, device)
            print(f"[{algorithm}] round {r+1}/{rounds} val_acc={val_metrics['accuracy']:.4f}")
            best_acc, best_state, best_round = _select_best_or_last(
                global_model, val_loader, use_val, best_acc, best_state, best_round, r, val_metrics
            )

    if use_val and best_state is not None:
        global_model.load_state_dict(best_state)
    return global_model, best_acc if use_val else 0.0, best_round
