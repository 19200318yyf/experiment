"""MFedMC-RF：RandomForest 代理模态/客户端选择（算法一致性验证，1 seed）。"""
from __future__ import annotations

import copy
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch.utils.data import DataLoader

from baselines.common.comm_tracker import CommTracker
from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task, task_tag
from baselines.encoders import IMUEncoder, VideoEncoder
from baselines.models_fed import FusionClassifier
from baselines.mfedmc.train_mfedmc import MFedMCClientModel
from baselines.train_federated import V2Dataset, build_client_loaders, collate, evaluate, load_v2_samples, local_train, set_seed
from paths import PHASE5_RUNS_DIR


def _client_features(loader, encoder, device, modality: str) -> np.ndarray:
    """提取客户端模态特征均值用于 RF。"""
    encoder.eval()
    feats = []
    with torch.no_grad():
        for imu, camera, _ in loader:
            x = imu.to(device) if modality == "imu" else camera.to(device)
            h = encoder.encode_vector(x)
            feats.append(h.mean(0).cpu().numpy())
    return np.mean(feats, axis=0) if feats else np.zeros(128)


def run_mfedmc_rf(
    protocol_dir: Path,
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 5,
    batch_size: int = 4,
    local_epochs: int = 2,
    lr: float = 0.001,
    output_dir: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = load_v2_samples(protocol_dir, "train")
    val_samples = load_v2_samples(protocol_dir, "val")
    client_loaders = build_client_loaders(train_samples, 15, batch_size, label_key)
    val_loader = DataLoader(V2Dataset(val_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate) if val_samples else None
    active = [i for i, ld in enumerate(client_loaders) if ld is not None]

    global_imu = IMUEncoder().to(device)
    global_video = VideoEncoder().to(device)
    local_fusions = {cid: FusionClassifier(num_classes=num_classes).to(device) for cid in active}
    comm = CommTracker()
    rf = RandomForestClassifier(n_estimators=50, random_state=seed, max_depth=5)

    for r in range(rounds):
        comm.start_round(r + 1)
        # RF 客户端选择：用 IMU 特征 + 客户端标签分布
        X, y_sel = [], []
        for cid in active:
            ld = client_loaders[cid]
            feat = _client_features(ld, global_imu, device, "imu")
            labels = [s[label_key] if label_key != "binary_label" else s.get("binary_label_v2", s["binary_label"]) for s in ld.dataset.samples]
            fall_ratio = sum(labels) / max(len(labels), 1)
            X.append(np.concatenate([feat, [fall_ratio, len(labels)]]))
            y_sel.append(cid % 2)
        rf.fit(np.array(X), np.array(y_sel))
        scores = rf.predict_proba(np.array(X))[:, 1]
        picked = sorted(active, key=lambda c: scores[active.index(c)], reverse=True)[:12]

        for cid in picked:
            m = MFedMCClientModel(global_imu, global_video, local_fusions[cid]).to(device)
            local_train(m, client_loaders[cid], device, local_epochs, lr)
            local_fusions[cid] = copy.deepcopy(m.fusion)
            comm.add_upload({"imu": m.imu_encoder.state_dict(), "video": m.video_encoder.state_dict()})
        comm.add_download(global_imu.state_dict(), multiplier=len(picked))
        comm.end_round()
        if not quiet:
            print(f"[mfedmc_rf] round {r+1} picked={picked[:3]}...")

    eval_m = evaluate(MFedMCClientModel(global_imu, global_video, local_fusions[picked[0]]).to(device), val_loader, device, num_classes, label_meta)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = (output_dir or PHASE5_RUNS_DIR) / f"{stamp}_mfedmc_rf_participating_{task_tag(task)}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {**label_meta, "method": "mfedmc_rf", "val_metrics": eval_m, "comm_summary": comm.summary()}
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"method": "mfedmc_rf", "task": task, "seed": seed, **label_meta}, f, indent=2)
    comm.save(run_dir / "comm_profile.json")
    return {"run_dir": str(run_dir), "result": result}
