"""phase5 联邦训练核心（FedAvg / FedPer + 通信追踪）。"""
from __future__ import annotations

import copy
import json
import pickle
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from baselines.common.comm_tracker import CommTracker, tensor_bytes
from baselines.common.compute_profiler import ComputeProfiler
from baselines.common.metrics import compute_metrics, label_meta_binary
from baselines.common.task_config import resolve_task, task_tag
from baselines.models_fed import FedAvgMultimodal, FedPerMultimodal, merge_fedper_state, split_fedper_state


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_v2_samples(data_dir: Path, split: str) -> list[dict]:
    path = data_dir / "proposed" / f"{split}.pkl"
    if not path.exists():
        return []
    with open(path, "rb") as f:
        return pickle.load(f)


class V2Dataset(torch.utils.data.Dataset):
    def __init__(self, samples: list[dict], label_key: str = "binary_label"):
        self.samples = samples
        self.label_key = label_key

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        imu = torch.tensor(s["imu"], dtype=torch.float32)
        camera = torch.tensor(s["camera"], dtype=torch.float32)
        if self.label_key == "binary_label":
            y_val = s.get("binary_label_v2", s["binary_label"])
        else:
            y_val = s[self.label_key]
        y = torch.tensor(y_val, dtype=torch.long)
        return imu, camera, y


def collate(batch):
    imu = torch.stack([b[0] for b in batch])
    camera = torch.stack([b[1] for b in batch])
    y = torch.stack([b[2] for b in batch])
    return imu, camera, y


def build_client_loaders(
    train_samples: list[dict],
    num_clients: int,
    batch_size: int,
    label_key: str = "binary_label",
) -> list[DataLoader | None]:
    by_client: dict[int, list] = {i: [] for i in range(num_clients)}
    for s in train_samples:
        by_client[s["client_id"]].append(s)
    loaders = []
    for cid in range(num_clients):
        if by_client[cid]:
            ds = V2Dataset(by_client[cid], label_key)
            loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=collate))
        else:
            loaders.append(None)
    return loaders


def evaluate(model, loader, device, num_classes: int = 2, label_meta: dict | None = None) -> dict:
    if loader is None or len(loader.dataset) == 0:
        return compute_metrics([], [], num_classes=num_classes, label_meta=label_meta)
    model.eval()
    y_true, y_pred, probs = [], [], []
    with torch.no_grad():
        for imu, camera, y in loader:
            imu, camera = imu.to(device), camera.to(device)
            logits = model(imu, camera)
            pred = logits.argmax(1)
            prob = torch.softmax(logits, dim=1)
            y_true.extend(y.tolist())
            y_pred.extend(pred.cpu().tolist())
            probs.extend(prob.cpu().numpy())
    return compute_metrics(y_true, y_pred, np.array(probs), num_classes=num_classes, label_meta=label_meta)


def local_train(model, loader, device, local_epochs: int, lr: float, trainable_filter=None) -> None:
    model.train()
    params = [p for n, p in model.named_parameters() if p.requires_grad]
    if trainable_filter is not None:
        params = [p for n, p in model.named_parameters() if trainable_filter(n) and p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(local_epochs):
        for imu, camera, y in loader:
            imu, camera, y = imu.to(device), camera.to(device), y.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(imu, camera), y)
            loss.backward()
            opt.step()


def fedavg_round(
    global_model: FedAvgMultimodal,
    client_loaders: list,
    picked: list[int],
    device,
    local_epochs: int,
    lr: float,
    comm: CommTracker,
) -> FedAvgMultimodal:
    global_sd = global_model.state_dict()
    comm.add_download(global_sd, multiplier=len(picked))
    local_models = []
    counts = []
    for cid in picked:
        local = copy.deepcopy(global_model)
        local_train(local, client_loaders[cid], device, local_epochs, lr)
        comm.add_upload(local.state_dict())
        local_models.append(local)
        counts.append(len(client_loaders[cid].dataset))

    weights = [c / sum(counts) for c in counts]
    avg_sd = {k: torch.zeros_like(global_sd[k], dtype=torch.float32, device="cpu") for k in global_sd}
    for local, w in zip(local_models, weights):
        lsd = {k: v.detach().cpu() for k, v in local.state_dict().items()}
        for k in global_sd:
            avg_sd[k] += lsd[k].float() * w
    new_sd = {}
    for k, v in global_sd.items():
        new_sd[k] = avg_sd[k].to(dtype=v.dtype) if v.dtype.is_floating_point else avg_sd[k].round().to(dtype=v.dtype)
    global_model.load_state_dict(new_sd)
    return global_model


def fedper_round(
    global_encoders: dict,
    local_heads: dict[int, dict],
    client_loaders: list,
    picked: list[int],
    device,
    num_classes: int,
    local_epochs: int,
    lr: float,
    comm: CommTracker,
) -> tuple[dict, dict[int, dict]]:
    comm.add_download(global_encoders, multiplier=len(picked))
    enc_updates = []
    counts = []
    for cid in picked:
        model = FedPerMultimodal(num_classes=num_classes)
        model.load_state_dict(merge_fedper_state(global_encoders, local_heads[cid]))
        model.to(device)
        local_train(
            model, client_loaders[cid], device, local_epochs, lr,
            trainable_filter=lambda n: n.startswith("fusion."),
        )
        g_sd, l_sd = split_fedper_state(model)
        g_sd = {k: v.cpu() for k, v in g_sd.items()}
        l_sd = {k: v.cpu() for k, v in l_sd.items()}
        comm.add_upload(g_sd)
        enc_updates.append(g_sd)
        local_heads[cid] = l_sd
        counts.append(len(client_loaders[cid].dataset))

    weights = [c / sum(counts) for c in counts]
    avg_sd = {k: torch.zeros_like(global_encoders[k], dtype=torch.float32) for k in global_encoders}
    for upd, w in zip(enc_updates, weights):
        for k in global_encoders:
            avg_sd[k] += upd[k].float().cpu() * w
    new_enc = {}
    for k, v in global_encoders.items():
        new_enc[k] = avg_sd[k].to(dtype=v.dtype) if v.dtype.is_floating_point else avg_sd[k].round().to(dtype=v.dtype)
    return new_enc, local_heads


def run_federated_experiment(
    method: str,
    protocol_dir: Path,
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 5,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    clients_per_round: int = 12,
    num_clients: int = 15,
    output_dir: Path | None = None,
    quiet: bool = False,
    run_profile: str | None = None,
) -> dict[str, Any]:
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = load_v2_samples(protocol_dir, "train")
    val_samples = load_v2_samples(protocol_dir, "val")

    client_loaders = build_client_loaders(train_samples, num_clients, batch_size, label_key)
    val_loader = (
        DataLoader(V2Dataset(val_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate)
        if val_samples else None
    )
    active = [i for i, ld in enumerate(client_loaders) if ld is not None]
    comm = CommTracker()
    profiler = ComputeProfiler()
    round_history = []

    if method == "fedavg":
        model = FedAvgMultimodal(num_classes=num_classes).to(device)
        best_acc, best_state, best_round = -1.0, None, 0
        for r in range(rounds):
            comm.start_round(r + 1)
            profiler.reset()
            picked = random.sample(active, min(clients_per_round, len(active)))
            comm.set_selected_clients(picked)
            comm.set_client_modalities({cid: ["imu", "video"] for cid in picked})
            with profiler.section("train"):
                model = fedavg_round(model, client_loaders, picked, device, local_epochs, lr, comm)
            val_m = evaluate(model, val_loader, device, num_classes, label_meta)
            rec = comm.end_round()
            rec.update(profiler.as_dict())
            rec["val_accuracy"] = val_m.get("accuracy", 0.0)
            rec["val_macro_f1"] = val_m.get("macro_f1", 0.0)
            round_history.append(rec)
            if val_m["accuracy"] > best_acc:
                best_acc = val_m["accuracy"]
                best_state = copy.deepcopy(model.state_dict())
                best_round = r + 1
            if not quiet:
                print(f"[fedavg] round {r+1} val_acc={val_m['accuracy']:.2f}")
        if best_state:
            model.load_state_dict(best_state)
        final_metrics = evaluate(model, val_loader, device, num_classes, label_meta)

    elif method == "fedper":
        base = FedPerMultimodal(num_classes=num_classes)
        global_enc, _ = split_fedper_state(base)
        local_heads: dict[int, dict] = {
            cid: copy.deepcopy(split_fedper_state(copy.deepcopy(base))[1]) for cid in active
        }
        best_acc, best_enc, best_heads, best_round = -1.0, None, None, 0
        for r in range(rounds):
            comm.start_round(r + 1)
            profiler.reset()
            picked = random.sample(active, min(clients_per_round, len(active)))
            comm.set_selected_clients(picked)
            comm.set_client_modalities({cid: ["imu", "video"] for cid in picked})
            with profiler.section("train"):
                global_enc, local_heads = fedper_round(
                    global_enc, local_heads, client_loaders, picked, device,
                    num_classes, local_epochs, lr, comm,
                )
            eval_model = FedPerMultimodal(num_classes=num_classes).to(device)
            merged = merge_fedper_state(global_enc, local_heads[picked[0]])
            eval_model.load_state_dict(merged)
            val_m = evaluate(eval_model, val_loader, device, num_classes, label_meta)
            rec = comm.end_round()
            rec.update(profiler.as_dict())
            rec["val_accuracy"] = val_m.get("accuracy", 0.0)
            round_history.append(rec)
            if val_m["accuracy"] > best_acc:
                best_acc = val_m["accuracy"]
                best_enc = copy.deepcopy(global_enc)
                best_heads = copy.deepcopy(local_heads)
                best_round = r + 1
            if not quiet:
                print(f"[fedper] round {r+1} val_acc={val_m['accuracy']:.2f}")
        eval_model = FedPerMultimodal(num_classes=num_classes).to(device)
        if best_enc and best_heads:
            eval_model.load_state_dict(merge_fedper_state(best_enc, best_heads[picked[0]]))
        final_metrics = evaluate(eval_model, val_loader, device, num_classes, label_meta)
        model = eval_model
    else:
        raise ValueError(f"未知方法: {method}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    profile_suffix = f"_{run_profile}" if run_profile else ""
    tag = f"{stamp}_{method}_participating_v2fp_{task_tag(task)}_s{seed}{profile_suffix}"
    if output_dir is None:
        from paths import PHASE5_RUNS_DIR
        run_dir = PHASE5_RUNS_DIR / tag
    else:
        run_dir = Path(output_dir) / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    result = {
        **label_meta,
        "method": method,
        "best_val_acc": best_acc if val_loader else None,
        "best_round": best_round,
        "val_metrics": final_metrics,
        "comm_summary": comm.summary(),
        "round_history": round_history,
    }
    config = {
        "method": method,
        "task": task,
        "protocol_dir": str(protocol_dir),
        "seed": seed,
        "rounds": rounds,
        "batch_size": batch_size,
        "local_epochs": local_epochs,
        "lr": lr,
        "clients_per_round": clients_per_round,
        "num_classes": num_classes,
        **label_meta,
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    comm.save(run_dir / "comm_profile.json")
    return {"run_dir": str(run_dir), "result": result}
