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


def _macro_f1(y_true: list[int], y_pred: list[int], num_classes: int) -> float:
    if not y_true or num_classes <= 0:
        return 0.0
    scores = []
    for cls in range(num_classes):
        tp = sum(t == cls and p == cls for t, p in zip(y_true, y_pred))
        fp = sum(t != cls and p == cls for t, p in zip(y_true, y_pred))
        fn = sum(t == cls and p != cls for t, p in zip(y_true, y_pred))
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        scores.append(
            2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        )
    return 100.0 * (sum(scores) / num_classes)


def evaluate(model: nn.Module, loader: DataLoader | None, device: torch.device) -> dict:
    if loader is None:
        return {"accuracy": 0.0, "macro_f1": 0.0, "loss": 0.0, "n": 0}
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    num_classes = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            num_classes = int(logits.shape[1])
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            pred = logits.argmax(dim=1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)
            y_true.extend(y.detach().cpu().tolist())
            y_pred.extend(pred.detach().cpu().tolist())
    acc = 100.0 * correct / max(total, 1)
    return {
        "accuracy": acc,
        "macro_f1": _macro_f1(y_true, y_pred, num_classes),
        "loss": loss_sum / max(total, 1),
        "n": total,
    }


def _val_score(val_metrics: dict, num_classes: int) -> float:
    if num_classes == 2:
        return float(val_metrics["accuracy"])
    return float(val_metrics["macro_f1"])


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
    best_score = -float("inf")
    best_state = None
    best_round = rounds if not use_val else None

    for r in range(rounds):
        _local_train_epochs(model, train_loader, optimizer, device, local_epochs)
        if use_val:
            val_metrics = evaluate(model, val_loader, device)
            val_score = _val_score(val_metrics, num_classes)
            if val_score > best_score:
                best_score = val_score
                best_round = r + 1
                best_state = copy.deepcopy(model.state_dict())
            if verbose:
                print(
                    f"[centralized] round {r+1}/{rounds} "
                    f"val_score={val_score:.4f}, best_round={best_round}"
                )

    if use_val:
        if best_state is None:
            raise RuntimeError("启用了验证集，但训练过程中没有保存任何最佳模型")
        model.load_state_dict(best_state)
    return model, best_score if use_val else 0.0, best_round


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
    best_score = -float("inf")
    best_state = None
    best_round = rounds if not use_val else None

    for r in range(rounds):
        k = min(clients_per_round, len(active))
        picked = random.sample(active, k)
        selected = [(cid, len(train_loaders[cid].dataset)) for cid in picked]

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

        if use_val:
            val_metrics = evaluate(global_model, val_loader, device)
            val_score = _val_score(val_metrics, num_classes)
            if val_score > best_score:
                best_score = val_score
                best_round = r + 1
                best_state = copy.deepcopy(global_model.state_dict())
            if verbose:
                print(
                    f"[{algorithm}] round {r+1}/{rounds} "
                    f"val_score={val_score:.4f}, best_round={best_round}"
                )

    if use_val:
        if best_state is None:
            raise RuntimeError("启用了验证集，但训练过程中没有保存任何最佳模型")
        global_model.load_state_dict(best_state)
    return global_model, best_score if use_val else 0.0, best_round
