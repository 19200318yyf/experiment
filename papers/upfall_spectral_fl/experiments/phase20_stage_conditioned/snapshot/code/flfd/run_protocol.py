#!/usr/bin/env python3
"""Run FL-FD on an arbitrary protocol directory, including strict inner-val splits."""
from __future__ import annotations

import json
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
for path in (CODE, CODE / "flfd", CODE / "tools", CODE / "baselines"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from baselines.common.metrics import compute_metrics  # noqa: E402
from baselines.common.task_config import resolve_task  # noqa: E402
from baselines.protocol_utils import split_inner_val  # noqa: E402
from flfd.model import ImageDataset, get_device  # noqa: E402
from flfd.trainer import samples_to_client_loaders, set_seed, train_federated  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


def load_pkl(path: Path) -> list:
    if not path.exists():
        return []
    with path.open("rb") as handle:
        return pickle.load(handle)


def run_flfd_protocol(
    protocol_dir: Path,
    *,
    task: str = "multiclass",
    seed: int = 42,
    rounds: int = 200,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    momentum: float = 0.0001,
    clients_per_round: int = 12,
    eval_split: str = "val",
    inner_val_trial: int | None = None,
    output_dir: Path,
    run_profile: str | None = None,
    quiet: bool = False,
) -> dict:
    cfg = resolve_task(task)
    num_classes = int(cfg["num_classes"])
    label_key = str(cfg["label_key"])
    label_meta = {key: value for key, value in cfg.items() if key != "num_classes"}
    set_seed(seed)
    device = get_device()
    root = protocol_dir / "flfd" / "TS+C1"
    train_samples = load_pkl(root / "train.pkl")
    eval_samples = load_pkl(root / f"{eval_split}.pkl")
    if not train_samples or not eval_samples:
        raise FileNotFoundError(root)
    if inner_val_trial is not None:
        train_samples, select_samples = split_inner_val(train_samples, int(inner_val_trial))
    elif eval_split == "val":
        select_samples = eval_samples
    else:
        select_samples = load_pkl(root / "val.pkl")
    client_ids = list(range(15))
    train_loaders, val_loader = samples_to_client_loaders(
        train_samples, select_samples, label_key, batch_size, client_ids,
    )
    model, best_score, best_round = train_federated(
        train_loaders, val_loader, num_classes, rounds, local_epochs, lr, momentum,
        clients_per_round, "fedavg", "batchnorm", device, fedprox_mu=0.0, verbose=not quiet,
    )
    eval_loader = DataLoader(ImageDataset(eval_samples, label_key), batch_size=batch_size, shuffle=False)
    model.eval()
    import torch
    y_true, y_pred, probs = [], [], []
    with torch.no_grad():
        for xb, yb in eval_loader:
            xb = xb.to(device)
            logits = model(xb)
            y_true.extend(yb.tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
            probs.extend(torch.softmax(logits, dim=1).cpu().numpy())
    import numpy as np
    metrics = compute_metrics(y_true, y_pred, np.asarray(probs), num_classes=num_classes, label_meta=label_meta)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_flfd_{task}_s{seed}_{run_profile or 'phase16'}"
    run_dir = output_dir / tag
    run_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "method": "flfd",
        "task": task,
        "seed": seed,
        "best_round": best_round,
        "best_val_score": best_score,
        f"{eval_split}_metrics": metrics,
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (run_dir / "run_config.json").write_text(json.dumps({
        "method": "flfd", "task": task, "seed": seed, "rounds": rounds,
        "learning_rate": lr, "momentum": momentum, "local_epochs": local_epochs,
        "batch_size": batch_size, "clients_per_round": clients_per_round,
        "eval_split": eval_split, "inner_val_trial": inner_val_trial,
        "protocol_dir": str(protocol_dir),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.save(model.state_dict(), run_dir / "model.pt")
    (run_dir / "DONE.json").write_text(json.dumps({
        "status": "DONE", "best_round": best_round,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n", encoding="utf-8")
    return {"run_dir": str(run_dir), "result": result}
