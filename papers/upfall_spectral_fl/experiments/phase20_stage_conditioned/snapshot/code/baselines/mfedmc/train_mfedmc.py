"""MFedMC-NN：模态选择 + 客户端选择 + NN 本地融合。"""
from __future__ import annotations

import copy
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from baselines.common.comm_tracker import CommTracker
from baselines.common.compute_profiler import ComputeProfiler
from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task, task_tag
from baselines.encoders import IMUEncoder, VideoEncoder
from baselines.models_fed import FusionClassifier
from baselines.common.client_modality_mask import assign_client_modalities
from baselines.common.sample_missing_mask import apply_sample_visual_missing
from baselines.train_federated import build_client_loaders, collate, evaluate, load_v2_samples, local_train, set_seed, V2Dataset
from paths import PHASE5_RUNS_DIR
from torch.utils.data import DataLoader


class ModalityEncoderWrapper(torch.nn.Module):
    def __init__(self, encoder: torch.nn.Module, modality: str):
        super().__init__()
        self.encoder = encoder
        self.modality = modality

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.modality == "imu":
            return self.encoder.encode_vector(x)
        return self.encoder.encode_vector(x)


class MFedMCClientModel(torch.nn.Module):
    def __init__(self, global_imu: IMUEncoder, global_video: VideoEncoder, local_fusion: FusionClassifier):
        super().__init__()
        self.imu_encoder = copy.deepcopy(global_imu)
        self.video_encoder = copy.deepcopy(global_video)
        self.fusion = copy.deepcopy(local_fusion)

    def forward(self, imu, camera):
        hi = self.imu_encoder.encode_vector(imu)
        hv = self.video_encoder.encode_vector(camera)
        return self.fusion(hi, hv)


def average_fusion(fusions: dict[int, FusionClassifier], client_ids: list[int]) -> FusionClassifier:
    states = [fusions[cid].state_dict() for cid in client_ids]
    averaged = copy.deepcopy(states[0])
    for key in averaged:
        stacked = torch.stack([state[key].float().cpu() for state in states], dim=0)
        averaged[key] = stacked.mean(dim=0).to(dtype=states[0][key].dtype)
    out = copy.deepcopy(fusions[client_ids[0]])
    out.load_state_dict(averaged)
    return out


def modality_priority_shap_proxy(loss_imu: float, loss_video: float, size_imu: int, size_video: int) -> list[float]:
    """轻量 Shapley 代理：损失越低贡献越高。"""
    contrib_imu = 1.0 / (loss_imu + 1e-6)
    contrib_video = 1.0 / (loss_video + 1e-6)
    size_penalty_imu = size_imu / (size_imu + size_video + 1)
    size_penalty_video = size_video / (size_imu + size_video + 1)
    return [contrib_imu * (1 - size_penalty_imu), contrib_video * (1 - size_penalty_video)]


def run_mfedmc_nn(
    protocol_dir: Path,
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 20,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    clients_per_round: int = 12,
    num_clients: int = 15,
    top_modalities: int = 2,
    output_dir: Path | None = None,
    quiet: bool = False,
    use_client_modality_ratio: bool = False,
    sample_visual_missing_rate: float = 0.0,
    selection_mode: str = "full",
    eval_split: str = "val",
    selection_metric: str = "macro_f1",
    inner_val_trial: int | None = None,
    run_profile: str | None = None,
) -> dict[str, Any]:
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from baselines.protocol_utils import split_inner_val

    train_samples = load_v2_samples(protocol_dir, "train")
    eval_samples = load_v2_samples(protocol_dir, eval_split)
    if sample_visual_missing_rate > 0:
        cm = assign_client_modalities(num_clients, seed=seed) if use_client_modality_ratio else None
        train_samples = apply_sample_visual_missing(
            train_samples, sample_visual_missing_rate, seed=seed,
            client_modalities=cm,
        )
    if inner_val_trial is not None:
        train_samples, select_samples = split_inner_val(train_samples, int(inner_val_trial))
    elif eval_split == "val":
        select_samples = eval_samples
    else:
        select_samples = load_v2_samples(protocol_dir, "val")
    client_loaders = build_client_loaders(train_samples, num_clients, batch_size, label_key)
    select_loader = DataLoader(V2Dataset(select_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate) if select_samples else None
    eval_loader = DataLoader(V2Dataset(eval_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate)

    global_imu = IMUEncoder().to(device)
    global_video = VideoEncoder().to(device)
    local_fusions: dict[int, FusionClassifier] = {
        cid: FusionClassifier(num_classes=num_classes).to(device) for cid in range(num_clients)
    }
    active = [i for i, ld in enumerate(client_loaders) if ld is not None]
    comm = CommTracker()
    profiler = ComputeProfiler()
    client_loss_ema = {cid: 1.0 for cid in active}
    round_history = []
    best_score, best_imu, best_vid, best_fusion, best_round = -1.0, None, None, None, 0

    for r in range(rounds):
        comm.start_round(r + 1)
        profiler.reset()
        with profiler.section("selection"):
            if selection_mode == "modality_only":
                picked = random.sample(active, min(clients_per_round, len(active)))
            else:
                priorities = sorted(active, key=lambda c: client_loss_ema[c], reverse=True)
                picked = priorities[: min(clients_per_round, len(priorities))]

        mod_losses = [0.0, 0.0]
        for cid in picked:
            m = MFedMCClientModel(global_imu, global_video, local_fusions[cid]).to(device)
            for mod_idx, (enc, name) in enumerate([(global_imu, "imu"), (global_video, "video")]):
                sub = copy.deepcopy(m)
                for p in sub.parameters():
                    p.requires_grad = False
                for p in getattr(sub, f"{name}_encoder").parameters():
                    p.requires_grad = True
                opt = torch.optim.SGD(getattr(sub, f"{name}_encoder").parameters(), lr=lr)
                sub.train()
                loss_sum, n = 0.0, 0
                for _ in range(local_epochs):
                    for imu, camera, y in client_loaders[cid]:
                        imu, camera, y = imu.to(device), camera.to(device), y.to(device)
                        opt.zero_grad()
                        x = imu if name == "imu" else camera
                        h = getattr(sub, f"{name}_encoder").encode_vector(x)
                        logits = sub.fusion(h, torch.zeros_like(h))
                        loss = F.cross_entropy(logits, y)
                        loss.backward()
                        opt.step()
                        loss_sum += loss.item()
                        n += 1
                mod_losses[mod_idx] += loss_sum / max(n, 1)

        pri = modality_priority_shap_proxy(mod_losses[0], mod_losses[1], 1, 1)
        if selection_mode == "client_only":
            selected_mods = ["imu", "video"]
        elif selection_mode == "modality_only":
            selected_mods = ["imu", "video"] if top_modalities >= 2 else (["imu"] if pri[0] >= pri[1] else ["video"])
        else:
            selected_mods = ["imu", "video"] if top_modalities >= 2 else (["imu"] if pri[0] >= pri[1] else ["video"])

        imu_updates, vid_updates, counts = [], [], []
        for cid in picked:
            m = MFedMCClientModel(global_imu, global_video, local_fusions[cid]).to(device)
            local_train(m, client_loaders[cid], device, local_epochs, lr, trainable_filter=lambda n: "fusion" in n or any(x in n for x in selected_mods))
            if "imu" in selected_mods:
                imu_updates.append({k: v.cpu() for k, v in m.imu_encoder.state_dict().items()})
            if "video" in selected_mods:
                vid_updates.append({k: v.cpu() for k, v in m.video_encoder.state_dict().items()})
            local_fusions[cid] = copy.deepcopy(m.fusion)
            counts.append(len(client_loaders[cid].dataset))
            comm.add_upload({**({"imu": imu_updates[-1]} if "imu" in selected_mods else {}), **({"video": vid_updates[-1]} if "video" in selected_mods else {})})

        dl_sd = global_imu.state_dict()
        comm.add_download(dl_sd, multiplier=len(picked))
        if "video" in selected_mods:
            comm.add_download(global_video.state_dict(), multiplier=len(picked))

        if imu_updates and counts:
            w = [c / sum(counts) for c in counts]
            avg = {k: sum(u[k].float().cpu() * w[i] for i, u in enumerate(imu_updates)) for k in imu_updates[0]}
            global_imu.load_state_dict({k: avg[k].to(dtype=v.dtype) for k, v in dl_sd.items()})
        if vid_updates and counts:
            w = [c / sum(counts) for c in counts]
            avg = {k: sum(u[k].float().cpu() * w[i] for i, u in enumerate(vid_updates)) for k in vid_updates[0]}
            global_video.load_state_dict({k: avg[k].to(dtype=v.dtype) for k, v in global_video.state_dict().items()})

        eval_fusion = average_fusion(local_fusions, active)
        eval_m = MFedMCClientModel(global_imu, global_video, eval_fusion).to(device)
        val_m = evaluate(eval_m, select_loader, device, num_classes, label_meta) if select_loader is not None else {"accuracy": 0.0, "macro_f1": 0.0}
        score = float(val_m.get(selection_metric, val_m.get("accuracy", 0.0)))
        client_loss_ema[picked[0]] = 0.9 * client_loss_ema[picked[0]] + 0.1 * (1.0 / (val_m.get("macro_f1", 1) + 1e-6))
        rec = comm.end_round()
        rec.update(profiler.as_dict())
        rec["selected_modalities"] = selected_mods
        rec["val_accuracy"] = val_m.get("accuracy", 0)
        rec["val_macro_f1"] = val_m.get("macro_f1", 0)
        rec["selection_score"] = score
        round_history.append(rec)
        if score > best_score:
            best_score = score
            best_imu = copy.deepcopy(global_imu.state_dict())
            best_vid = copy.deepcopy(global_video.state_dict())
            best_fusion = copy.deepcopy(eval_fusion.state_dict())
            best_round = r + 1
        if not quiet:
            print(f"[mfedmc_nn] round {r+1} val_{selection_metric}={score:.2f} mods={selected_mods}")

    if best_imu:
        global_imu.load_state_dict(best_imu)
        global_video.load_state_dict(best_vid)
    eval_fusion = FusionClassifier(num_classes=num_classes).to(device)
    if best_fusion is not None:
        eval_fusion.load_state_dict(best_fusion)
    else:
        eval_fusion = average_fusion(local_fusions, active)
    final_m = evaluate(MFedMCClientModel(global_imu, global_video, eval_fusion).to(device), eval_loader, device, num_classes, label_meta)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_mfedmc_nn_{eval_split}_{task_tag(task)}_s{seed}"
    if run_profile:
        tag += f"_{run_profile}"
    if use_client_modality_ratio:
        tag += "_cmr"
    if sample_visual_missing_rate > 0:
        tag += f"_vm{int(sample_visual_missing_rate*100)}"
    run_dir = (output_dir or PHASE5_RUNS_DIR) / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {
        **label_meta,
        "method": "mfedmc_nn",
        "best_round": best_round,
        f"{eval_split}_metrics": final_m,
        "val_metrics": final_m if eval_split == "val" else None,
        "comm_summary": comm.summary(),
        "round_history": round_history,
        "use_client_modality_ratio": use_client_modality_ratio,
        "sample_visual_missing_rate": sample_visual_missing_rate,
        "selection_mode": selection_mode,
    }
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({"method": "mfedmc_nn", "task": task, "seed": seed, "num_classes": num_classes, **label_meta}, f, indent=2)
    comm.save(run_dir / "comm_profile.json")
    return {"run_dir": str(run_dir), "result": result}
