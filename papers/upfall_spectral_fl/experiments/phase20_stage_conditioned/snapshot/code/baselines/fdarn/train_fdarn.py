"""FDARN-adapted：共享/私有编码器 + 对抗 + 差分损失。"""
from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task, task_tag
from baselines.encoders import IMUEncoder, VideoEncoder
from baselines.fdarn.mcarn import RelationCalibration, collaborative_loss
from baselines.train_federated import V2Dataset, build_client_loaders, collate, evaluate, load_v2_samples, set_seed
from paths import PHASE5_RUNS_DIR
from torch.utils.data import DataLoader


class GradientReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class FDARNModel(nn.Module):
    def __init__(self, num_classes: int = 2, d_hid: int = 128, modality: str = "imu"):
        super().__init__()
        self.modality = modality
        self.shared_enc = IMUEncoder(d_hid) if modality == "imu" else VideoEncoder(d_hid)
        self.private_enc = IMUEncoder(d_hid) if modality == "imu" else VideoEncoder(d_hid)
        self.shared_cls = nn.Linear(d_hid, num_classes)
        self.private_cls = nn.Linear(d_hid, num_classes)
        self.domain_cls = nn.Linear(d_hid, 2)

    def encode(self, x):
        if self.modality == "imu":
            s = self.shared_enc.encode_vector(x)
            p = self.private_enc.encode_vector(x)
        else:
            s = self.shared_enc.encode_vector(x)
            p = self.private_enc.encode_vector(x)
        return s, p

    def forward(self, x, grl_lambda: float = 0.0):
        s, p = self.encode(x)
        domain_logit = self.domain_cls(GradientReverseFn.apply(s, grl_lambda))
        return self.shared_cls(s), self.private_cls(p), domain_logit, s, p


def diff_loss(s: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    s = F.normalize(s, dim=-1)
    p = F.normalize(p, dim=-1)
    return (s * p).sum(dim=-1).pow(2).mean()


def run_fdarn(
    protocol_dir: Path,
    client_modalities: dict[int, str],
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 20,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    output_dir: Path | None = None,
    quiet: bool = False,
) -> dict:
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = load_v2_samples(protocol_dir, "train")
    val_samples = load_v2_samples(protocol_dir, "val")

    by_mod: dict[str, list] = {"imu": [], "video": []}
    for s in train_samples:
        cid = s["client_id"]
        mod = client_modalities.get(cid, "imu")
        by_mod[mod].append(s)

    models = {m: FDARNModel(num_classes=num_classes, modality=m).to(device) for m in ("imu", "video")}
    opts = {m: torch.optim.Adam(models[m].parameters(), lr=lr) for m in models}
    val_loader = DataLoader(V2Dataset(val_samples, label_key), batch_size=batch_size, collate_fn=collate) if val_samples else None

    for r in range(rounds):
        for mod, samples in by_mod.items():
            if not samples:
                continue
            loader = DataLoader(V2Dataset(samples, label_key), batch_size=batch_size, shuffle=True, collate_fn=collate)
            model = models[mod]
            opt = opts[mod]
            model.train()
            for _ in range(local_epochs):
                for imu, camera, y in loader:
                    x = imu.to(device) if mod == "imu" else camera.to(device)
                    y = y.to(device)
                    opt.zero_grad()
                    sl, pl, dl, s, p = model(x, grl_lambda=0.1)
                    loss = (
                        F.cross_entropy(sl, y)
                        + F.cross_entropy(pl, y)
                        + F.cross_entropy(dl, torch.zeros(y.size(0), dtype=torch.long, device=device))
                        + 0.1 * diff_loss(s, p)
                    )
                    loss.backward()
                    opt.step()
        if not quiet:
            print(f"[fdarn] round {r+1} done")

    eval_model = models["imu"]
    if val_loader:
        class _IMUWrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, imu, camera):
                return self.m.shared_cls(self.m.shared_enc.encode_vector(imu))
        final_m = evaluate(_IMUWrap(eval_model), val_loader, device, num_classes, label_meta)
    else:
        final_m = compute_metrics([], [], num_classes=num_classes, label_meta=label_meta)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (output_dir or PHASE5_RUNS_DIR) / f"{stamp}_fdarn_participating_{task_tag(task)}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {**label_meta, "method": "fdarn", "val_metrics": final_m}
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"method": "fdarn", "task": task, "seed": seed, **label_meta}, f, indent=2)
    with open(run_dir / "comm_profile.json", "w", encoding="utf-8") as f:
        json.dump({"rounds": [], "summary": {}}, f)
    return {"run_dir": str(run_dir), "result": result}


class MCARNModel(FDARNModel):
    """FDARN + 关系校准 + 协作损失。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.relation_cal = RelationCalibration()

    def forward(self, x, grl_lambda: float = 0.0):
        s, p = self.encode(x)
        calibrated = self.relation_cal(s, p)
        domain_logit = self.domain_cls(GradientReverseFn.apply(s, grl_lambda))
        return self.shared_cls(calibrated), self.private_cls(p), domain_logit, s, p


def run_mcarn(
    protocol_dir: Path,
    client_modalities: dict[int, str],
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 5,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    output_dir: Path | None = None,
    quiet: bool = False,
) -> dict:
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = load_v2_samples(protocol_dir, "train")
    val_samples = load_v2_samples(protocol_dir, "val")
    by_mod: dict[str, list] = {"imu": [], "video": []}
    for s in train_samples:
        mod = client_modalities.get(s["client_id"], "imu")
        by_mod[mod].append(s)

    models = {m: MCARNModel(num_classes=num_classes, modality=m).to(device) for m in ("imu", "video")}
    opts = {m: torch.optim.Adam(models[m].parameters(), lr=lr) for m in models}
    val_loader = DataLoader(V2Dataset(val_samples, label_key), batch_size=batch_size, collate_fn=collate) if val_samples else None

    for r in range(rounds):
        for mod, samples in by_mod.items():
            if not samples:
                continue
            loader = DataLoader(V2Dataset(samples, label_key), batch_size=batch_size, shuffle=True, collate_fn=collate)
            model, opt = models[mod], opts[mod]
            model.train()
            for _ in range(local_epochs):
                for imu, camera, y in loader:
                    x = imu.to(device) if mod == "imu" else camera.to(device)
                    y = y.to(device)
                    opt.zero_grad()
                    sl, pl, dl, s, p = model(x, grl_lambda=0.1)
                    loss = (
                        F.cross_entropy(sl, y)
                        + F.cross_entropy(pl, y)
                        + F.cross_entropy(dl, torch.zeros(y.size(0), dtype=torch.long, device=device))
                        + 0.1 * diff_loss(s, p)
                        + 0.05 * collaborative_loss(s, p)
                    )
                    loss.backward()
                    opt.step()
        if not quiet:
            print(f"[mcarn] round {r+1} done")

    eval_model = models["imu"]

    class _IMUWrap(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, imu, camera):
            s, p = self.m.encode(imu)
            z = self.m.relation_cal(s, p)
            return self.m.shared_cls(z)

    final_m = evaluate(_IMUWrap(eval_model), val_loader, device, num_classes, label_meta) if val_loader else compute_metrics([], [], num_classes=num_classes, label_meta=label_meta)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (output_dir or PHASE5_RUNS_DIR) / f"{stamp}_mcarn_participating_{task_tag(task)}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {**label_meta, "method": "mcarn", "val_metrics": final_m}
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"method": "mcarn", "task": task, "seed": seed, **label_meta}, f, indent=2)
    with open(run_dir / "comm_profile.json", "w", encoding="utf-8") as f:
        json.dump({"rounds": [], "summary": {}}, f)
    return {"run_dir": str(run_dir), "result": result}
