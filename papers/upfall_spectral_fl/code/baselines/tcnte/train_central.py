"""TCNTE-MP-32 集中训练。"""
from __future__ import annotations

import json
import pickle
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task, task_tag
from baselines.tcnte.dataset import INPUT_XY, INPUT_XYV, SkeletonDataset, load_skeleton_pkl
from baselines.tcnte.network import build_tcnte_model


class FocalLoss(torch.nn.Module):
    def __init__(self, gamma: float = 2.0, weight: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, target, weight=self.weight, reduction="none")
        pt = torch.exp(-ce)
        return ((1 - pt) ** self.gamma * ce).mean()


def _input_dim(mode: str) -> int:
    return {"xy": INPUT_XY, "xyv": INPUT_XYV}.get(mode, INPUT_XYV)


def run_tcnte_train(
    variant: str,
    data_dir: Path,
    *,
    task: str = "binary",
    input_mode: str = "xyv",
    seed: int = 42,
    epochs: int = 50,
    batch_size: int = 4,
    lr: float = 1e-4,
    use_focal: bool = False,
    output_dir: Path | None = None,
    quiet: bool = False,
    run_profile: str | None = None,
) -> dict:
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sk_root = data_dir / "proposed_skeleton"
    if not sk_root.exists():
        sk_root = data_dir
    sk_train = sk_root / "train.pkl"
    sk_val = sk_root / "val.pkl"
    if not sk_train.exists():
        raise FileNotFoundError(f"缺少骨架数据: {sk_train}")
    train_samples = load_skeleton_pkl(sk_train)
    val_samples = load_skeleton_pkl(sk_val) if sk_val.exists() else []

    train_loader = DataLoader(SkeletonDataset(train_samples, label_key=label_key, input_mode=input_mode), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SkeletonDataset(val_samples, label_key=label_key, input_mode=input_mode), batch_size=batch_size, shuffle=False) if val_samples else None

    num_inputs = _input_dim(input_mode)
    model = build_tcnte_model(variant, num_inputs, num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    if use_focal:
        lbls = [s[label_key] if label_key != "binary_label" else s.get("binary_label_v2", s["binary_label"]) for s in train_samples]
        counts = np.bincount(lbls, minlength=num_classes)
        w = torch.tensor([1.0 / max(c, 1) for c in counts], dtype=torch.float32, device=device)
        criterion = FocalLoss(gamma=2.0, weight=w)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    best_acc, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
        if val_loader:
            model.eval()
            yt, yp, pr = [], [], []
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.to(device)
                    logits = model(x)
                    prob = torch.softmax(logits, dim=1)
                    yp.extend(logits.argmax(1).cpu().tolist())
                    yt.extend(y.tolist())
                    pr.extend(prob.cpu().numpy())
            vm = compute_metrics(yt, yp, np.array(pr), num_classes=num_classes, label_meta=label_meta)
            if vm["accuracy"] > best_acc:
                best_acc = vm["accuracy"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            if not quiet:
                print(f"[tcnte/{variant}] epoch {ep+1} val_acc={vm['accuracy']:.2f}")

    if best_state:
        model.load_state_dict(best_state)
    final_m = compute_metrics([], [], num_classes=num_classes, label_meta=label_meta)
    if val_loader:
        model.eval()
        yt, yp, pr = [], [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                logits = model(x)
                prob = torch.softmax(logits, dim=1)
                yp.extend(logits.argmax(1).cpu().tolist())
                yt.extend(y.tolist())
                pr.extend(prob.cpu().numpy())
        final_m = compute_metrics(yt, yp, np.array(pr), num_classes=num_classes, label_meta=label_meta)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    from paths import PHASE5_RUNS_DIR
    profile_suffix = f"_{run_profile}" if run_profile else ""
    run_dir = (output_dir or PHASE5_RUNS_DIR) / f"{stamp}_tcnte_{variant}_{task_tag(task)}_s{seed}{profile_suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {**label_meta, "method": f"tcnte_{variant}", "val_metrics": final_m, "input_mode": input_mode}
    config = {"variant": variant, "task": task, "input_mode": input_mode, "seed": seed, "epochs": epochs, **label_meta}
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "comm_profile.json", "w", encoding="utf-8") as f:
        json.dump({"rounds": [], "summary": {"note": "集中训练无联邦通信"}}, f)
    return {"run_dir": str(run_dir), "result": result}
