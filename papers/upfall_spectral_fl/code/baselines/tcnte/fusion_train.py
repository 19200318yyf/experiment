"""TCNTE + IMU 多模态融合训练。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task, task_tag
from baselines.encoders import IMUEncoder
from baselines.tcnte.dataset import joints_to_channels
from baselines.tcnte.network import TCNTransformer
from paths import PHASE5_RUNS_DIR


class TCNTEIMUDataset(Dataset):
    def __init__(self, samples: list[dict], input_mode: str = "xyv", label_key: str = "binary_label"):
        self.samples = samples
        self.input_mode = input_mode
        self.label_key = label_key

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        sk = s.get("joints")
        if sk is None:
            sk = s.get("skeleton", {}).get("joints")
        if sk is None:
            raise KeyError(f"样本缺少骨架关节: event_id={s.get('event_id')}")
        x = torch.tensor(joints_to_channels(sk, self.input_mode), dtype=torch.float32)
        imu = torch.tensor(s["imu"], dtype=torch.float32)
        y = torch.tensor(
            s.get("binary_label_v2", s["binary_label"]) if self.label_key == "binary_label" else s[self.label_key],
            dtype=torch.long,
        )
        return x, imu, y


class TCNTEIMUFusion(nn.Module):
    def __init__(self, num_inputs: int = 99, sk_dim: int = 32, d_hid: int = 128, num_classes: int = 2, fusion: str = "concat"):
        super().__init__()
        self.sk_dim = sk_dim
        self.d_hid = d_hid
        self.tcnte = TCNTransformer(num_inputs=num_inputs, d_model=sk_dim, num_classes=d_hid)
        self.imu_enc = IMUEncoder(d_hid=d_hid)
        self.fusion = fusion
        self.sk_proj = nn.Linear(sk_dim, d_hid)
        in_dim = sk_dim + d_hid if fusion == "concat" else d_hid
        self.cls = nn.Linear(in_dim, num_classes)

    def forward(self, sk, imu):
        h_sk_raw = self.tcnte(sk, return_features=True)
        h_imu = self.imu_enc.encode_vector(imu)
        if self.fusion == "concat":
            z = torch.cat([h_sk_raw, h_imu], dim=-1)
        else:
            h_sk = self.sk_proj(h_sk_raw)
            g = torch.sigmoid(self.gate(torch.cat([h_sk, h_imu], dim=-1)))
            z = g * h_sk + (1 - g) * h_imu
        return self.cls(z)


class TCNTEIMUGate(TCNTEIMUFusion):
    def __init__(self, num_inputs=99, sk_dim=32, d_hid=128, num_classes=2):
        super().__init__(num_inputs, sk_dim, d_hid, num_classes, fusion="gate")
        self.gate = nn.Linear(d_hid * 2, d_hid)


def run_tcnte_imu_fusion(
    data_dir: Path,
    fusion: str = "concat",
    *,
    task: str = "binary",
    seed: int = 42,
    epochs: int = 30,
    batch_size: int = 4,
    lr: float = 1e-4,
    output_dir: Path | None = None,
    run_profile: str | None = None,
) -> dict:
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sk_root = data_dir / "proposed_skeleton"
    import pickle
    train_path = sk_root / "train.pkl"
    val_path = sk_root / "val.pkl"
    if not train_path.exists():
        raise FileNotFoundError(f"缺少骨架多模态数据: {train_path}")
    with open(train_path, "rb") as f:
        train = pickle.load(f)
    val = []
    if val_path.exists():
        with open(val_path, "rb") as f:
            val = pickle.load(f)

    train_loader = DataLoader(TCNTEIMUDataset(train, label_key=label_key), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TCNTEIMUDataset(val, label_key=label_key), batch_size=batch_size, shuffle=False) if val else None

    ModelCls = TCNTEIMUFusion if fusion == "concat" else TCNTEIMUGate
    model = ModelCls(num_inputs=99, num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc, best_state = -1.0, None
    for ep in range(epochs):
        model.train()
        for sk, imu, y in train_loader:
            sk, imu, y = sk.to(device), imu.to(device), y.to(device)
            opt.zero_grad()
            F.cross_entropy(model(sk, imu), y).backward()
            opt.step()
        if val_loader:
            model.eval()
            yt, yp, pr = [], [], []
            with torch.no_grad():
                for sk, imu, y in val_loader:
                    sk, imu = sk.to(device), imu.to(device)
                    logits = model(sk, imu)
                    prob = torch.softmax(logits, 1)
                    yp.extend(logits.argmax(1).cpu().tolist())
                    yt.extend(y.tolist())
                    pr.extend(prob.cpu().numpy())
            vm = compute_metrics(yt, yp, np.array(pr), num_classes=num_classes, label_meta=label_meta)
            if vm["accuracy"] > best_acc:
                best_acc = vm["accuracy"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state:
        model.load_state_dict(best_state)
    final_m = compute_metrics([], [], num_classes=num_classes, label_meta=label_meta)
    if val_loader:
        model.eval()
        yt, yp, pr = [], [], []
        with torch.no_grad():
            for sk, imu, y in val_loader:
                sk, imu = sk.to(device), imu.to(device)
                logits = model(sk, imu)
                prob = torch.softmax(logits, 1)
                yp.extend(logits.argmax(1).cpu().tolist())
                yt.extend(y.tolist())
                pr.extend(prob.cpu().numpy())
        final_m = compute_metrics(yt, yp, np.array(pr), num_classes=num_classes, label_meta=label_meta)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    profile_suffix = f"_{run_profile}" if run_profile else ""
    run_dir = (output_dir or PHASE5_RUNS_DIR) / f"{stamp}_tcnte_imu_{fusion}_participating_v2fp_{task_tag(task)}_s{seed}{profile_suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {**label_meta, "method": f"tcnte_imu_{fusion}", "val_metrics": final_m}
    config = {"method": f"tcnte_imu_{fusion}", "task": task, "fusion": fusion, "seed": seed, "epochs": epochs, **label_meta}
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "comm_profile.json", "w") as f:
        json.dump({"rounds": [], "summary": {}}, f)
    return {"run_dir": str(run_dir), "result": result}
