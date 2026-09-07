"""Proposed 融合模型（A0–A4 等）在 phase5 v2 协议下的 FedAvg 训练。"""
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
from torch.utils.data import DataLoader

from baselines.common.comm_tracker import CommTracker
from baselines.common.compute_profiler import ComputeProfiler
from baselines.common.sample_missing_mask import apply_sample_visual_missing
from baselines.common.task_config import resolve_task, task_tag
from baselines.train_federated import (
    build_client_loaders,
    fedavg_round,
    load_v2_samples,
    set_seed,
    V2Dataset,
)
from fusion_models import build_fusion_model
from spectral_config import (
    SPECTRAL_ALIGN_STEPS,
    SPECTRAL_DESCRIPTOR_DIM,
    SPECTRAL_NUM_SEGMENTS,
    SPECTRAL_RFFT_BINS,
    SPECTRAL_SEGMENT_LENGTH,
)

PROPOSED_VARIANTS = frozenset({
    "A0", "A0L", "A1", "A1V", "A1I", "A1L", "A1LI", "A2", "A2L", "A3", "A3L",
    "A4", "A4L", "A4PL", "A4PLU", "A4PLR", "A4COS", "A4LN", "A4NR", "A4FC", "A4ND", "A4NC", "A4NH", "A4HO",
    "IMU", "IMUL", "VIDEO", "VIDEOL",
})

A4_FUSION_STATS_VARIANTS = frozenset({
    "A4", "A4L", "A4PL", "A4PLU", "A4PLR", "A4COS", "A4LN", "A4NR", "A4FC", "A4ND", "A4NC", "A4NH", "A4HO",
})

ROBUSTNESS_MISSING_RATES = (0.0, 0.2, 0.5, 1.0)


class V2DatasetWithMask(V2Dataset):
    """训练/验证样本，附带 video_missing 标记。"""

    def __getitem__(self, idx: int):
        imu, camera, y = super().__getitem__(idx)
        missing = bool(self.samples[idx].get("video_missing", False))
        return imu, camera, y, missing


def collate_with_mask(batch):
    imu = torch.stack([b[0] for b in batch])
    camera = torch.stack([b[1] for b in batch])
    y = torch.stack([b[2] for b in batch])
    missing = torch.tensor([bool(b[3]) for b in batch], dtype=torch.bool)
    return imu, camera, y, missing


def build_val_missing_flags(n: int, rate: float, seed: int) -> list[bool]:
    """固定 seed 生成验证集视觉缺失计划。"""
    if rate <= 0.0:
        return [False] * n
    if rate >= 1.0:
        return [True] * n
    rng = random.Random(seed + int(rate * 10000))
    return [rng.random() < rate for _ in range(n)]


def _apply_batch_video_missing(
    camera: torch.Tensor,
    missing: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按样本标记置零 camera，并返回 video_mask（1=可用）。"""
    vm = (~missing).float().to(device=camera.device, dtype=camera.dtype)
    cam = camera.clone()
    cam[missing] = 0.0
    return cam, vm


def _forward_proposed(model, imu, camera, video_mask: torch.Tensor | None = None):
    try:
        return model(imu, camera, video_mask=video_mask)
    except TypeError:
        return model(imu, camera)


def _apply_batch_imu_missing(
    imu: torch.Tensor,
    missing: torch.Tensor,
) -> torch.Tensor:
    im = imu.clone()
    im[missing] = 0.0
    return im


def evaluate_proposed(
    model,
    loader,
    device,
    num_classes: int,
    label_meta: dict | None = None,
    missing_modality: str = "video",
) -> dict:
    from baselines.common.metrics import compute_metrics

    if loader is None or len(loader.dataset) == 0:
        return compute_metrics([], [], num_classes=num_classes, label_meta=label_meta)
    model.eval()
    y_true, y_pred, probs = [], [], []
    with torch.no_grad():
        for imu, camera, y, missing in loader:
            imu = imu.to(device)
            missing = missing.to(device)
            if missing_modality == "imu":
                imu = _apply_batch_imu_missing(imu, missing)
                vm = None
                cam = camera.to(device)
            else:
                cam, vm = _apply_batch_video_missing(camera.to(device), missing)
            logits = _forward_proposed(model, imu, cam, video_mask=vm)
            pred = logits.argmax(1)
            prob = torch.softmax(logits, dim=1)
            y_true.extend(y.tolist())
            y_pred.extend(pred.cpu().tolist())
            probs.extend(prob.cpu().numpy())
    return compute_metrics(y_true, y_pred, np.array(probs), num_classes=num_classes, label_meta=label_meta)


def local_train_proposed(
    model,
    loader,
    device,
    local_epochs: int,
    lr: float,
) -> None:
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(local_epochs):
        for imu, camera, y, missing in loader:
            imu = imu.to(device)
            y = y.to(device)
            camera, vm = _apply_batch_video_missing(camera.to(device), missing.to(device))
            opt.zero_grad()
            loss = F.cross_entropy(_forward_proposed(model, imu, camera, video_mask=vm), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()


def fedavg_round_proposed(
    global_model,
    client_loaders,
    picked,
    device,
    local_epochs,
    lr,
    comm,
) -> torch.nn.Module:
    """Proposed 模型专用 FedAvg（支持 video_mask）。"""
    local_states = []
    for cid in picked:
        loader = client_loaders[cid]
        if loader is None:
            continue
        local_model = copy.deepcopy(global_model)
        local_train_proposed(local_model, loader, device, local_epochs, lr)
        state = local_model.state_dict()
        local_states.append(state)
        if comm is not None:
            comm.add_upload(state)
    if not local_states:
        return global_model
    avg = {k: torch.stack([s[k].float() for s in local_states]).mean(0) for k in local_states[0]}
    global_model.load_state_dict(avg)
    if comm is not None:
        comm.add_download(avg)
    return global_model


def _primary_score(metrics: dict, task: str, primary_metric: str = "auto") -> float:
    if primary_metric == "accuracy":
        return float(metrics.get("accuracy", 0.0))
    if primary_metric == "macro_f1":
        return float(metrics.get("macro_f1", metrics.get("accuracy", 0.0)))
    if task == "multiclass":
        return float(metrics.get("macro_f1", metrics.get("accuracy", 0.0)))
    return float(metrics.get("accuracy", 0.0))


def _collect_fusion_stats(model, loader, device) -> dict:
    """A4 系列：验证集上收集 gate/beta/residual 统计。"""
    if loader is None or len(loader.dataset) == 0:
        return {}
    model.eval()
    stats_acc: dict[str, list[float]] = {}
    with torch.no_grad():
        for imu, camera, _, missing in loader:
            imu = imu.to(device)
            cam, vm = _apply_batch_video_missing(camera.to(device), missing.to(device))
            out = model(imu, cam, collect_stats=True, video_mask=vm)
            if not isinstance(out, tuple):
                continue
            _, st_dict = out
            for k, v in st_dict.items():
                if isinstance(v, bool):
                    continue
                if isinstance(v, (int, float)):
                    stats_acc.setdefault(k, []).append(float(v))
    if not stats_acc:
        return {}
    return {k: float(sum(vs) / len(vs)) for k, vs in stats_acc.items()}


def run_proposed_experiment(
    variant: str,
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
    sample_visual_missing_rate: float = 0.0,
    eval_robustness: bool = False,
    eval_imu_robustness: bool = False,
    run_profile: str | None = None,
    primary_metric: str = "auto",
    eval_protocol_tag: str = "participating",
    held_out_eval: bool = False,
    spectral_num_segments: int = SPECTRAL_NUM_SEGMENTS,
    spectral_fft_length: int | None = None,
    spectral_window: str = "rectangular",
    spectral_keep_dc: bool = True,
) -> dict[str, Any]:
    if variant not in PROPOSED_VARIANTS:
        raise ValueError(f"未知 proposed 变体: {variant}")

    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    method = variant.lower()

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = load_v2_samples(protocol_dir, "train")
    eval_split = "test" if held_out_eval else "val"
    val_samples = load_v2_samples(protocol_dir, eval_split)

    if sample_visual_missing_rate > 0:
        train_samples = apply_sample_visual_missing(
            train_samples, sample_visual_missing_rate, seed=seed,
        )

    client_loaders = build_client_loaders(train_samples, num_clients, batch_size, label_key)
    for i, ld in enumerate(client_loaders):
        if ld is not None:
            ds = V2DatasetWithMask(ld.dataset.samples, label_key)
            client_loaders[i] = DataLoader(
                ds, batch_size=batch_size, shuffle=True, collate_fn=collate_with_mask,
            )

    val_missing_plans = {
        rate: build_val_missing_flags(len(val_samples), rate, seed)
        for rate in ROBUSTNESS_MISSING_RATES
    }
    val_loaders: dict[float, DataLoader | None] = {}
    for rate, flags in val_missing_plans.items():
        if not val_samples:
            val_loaders[rate] = None
            continue
        tagged = []
        for s, miss in zip(val_samples, flags):
            sc = dict(s)
            sc["video_missing"] = miss
            tagged.append(sc)
        ds = V2DatasetWithMask(tagged, label_key)
        val_loaders[rate] = DataLoader(
            ds, batch_size=batch_size, shuffle=False, collate_fn=collate_with_mask,
        )

    val_loader = val_loaders[0.0]
    eval_loader = val_loader
    loop_eval_loader = None if held_out_eval else val_loader
    active = [i for i, ld in enumerate(client_loaders) if ld is not None]
    comm = CommTracker()
    profiler = ComputeProfiler()
    round_history = []

    spectral_options = {
        "num_segments": spectral_num_segments,
        "spectral_fft_length": spectral_fft_length,
        "spectral_window": spectral_window,
        "spectral_keep_dc": spectral_keep_dc,
    }
    model = build_fusion_model(variant, num_classes, spectral_options=spectral_options).to(device)
    descriptor_mode = getattr(model, "descriptor_mode", None)
    residual_mode = getattr(model, "residual_mode", None)
    descriptor_tag = {
        "normalized_complex": "qcvnorm",
        "unnormalized_complex": "qcvraw",
        "normalized_real": "qcvreal",
    }.get(descriptor_mode)
    model_version = (
        f"{variant.lower()}_{descriptor_tag}_v2" if descriptor_tag else variant
    )
    best_score, best_state, best_round = -1.0, None, 0

    for r in range(rounds):
        comm.start_round(r + 1)
        profiler.reset()
        picked = random.sample(active, min(clients_per_round, len(active)))
        comm.set_selected_clients(picked)
        comm.set_client_modalities({cid: ["imu", "video"] for cid in picked})
        with profiler.section("train"):
            model = fedavg_round_proposed(
                model, client_loaders, picked, device, local_epochs, lr, comm,
            )
        if loop_eval_loader is not None:
            val_m = evaluate_proposed(model, loop_eval_loader, device, num_classes, label_meta)
        else:
            val_m = {"accuracy": 0.0, "macro_f1": 0.0}
        score = _primary_score(val_m, task, primary_metric)
        rec = comm.end_round()
        rec.update(profiler.as_dict())
        rec["val_accuracy"] = val_m.get("accuracy", 0.0)
        rec["val_macro_f1"] = val_m.get("macro_f1", 0.0)
        rec["val_primary_score"] = score
        if variant in A4_FUSION_STATS_VARIANTS and loop_eval_loader is not None:
            rec["fusion_stats"] = _collect_fusion_stats(model, loop_eval_loader, device)
        round_history.append(rec)
        if held_out_eval:
            best_state = copy.deepcopy(model.state_dict())
            best_round = r + 1
            best_score = score
        elif score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_round = r + 1
        if not quiet:
            if primary_metric == "accuracy" or (primary_metric == "auto" and task == "binary"):
                metric_name = "acc"
            elif primary_metric == "macro_f1":
                metric_name = "macro_f1"
            else:
                metric_name = "macro_f1" if task == "multiclass" else "acc"
            print(f"[{method}] round {r + 1} val_{metric_name}={score:.2f}")

    if best_state:
        model.load_state_dict(best_state)
    final_metrics = evaluate_proposed(model, eval_loader, device, num_classes, label_meta)

    robustness_metrics: dict[str, dict] = {}
    if eval_robustness:
        for rate in ROBUSTNESS_MISSING_RATES:
            vm = val_loaders[rate]
            if vm is None:
                continue
            tag = f"vm{int(rate * 100)}"
            robustness_metrics[tag] = evaluate_proposed(
                model, vm, device, num_classes, label_meta, missing_modality="video",
            )
    if eval_imu_robustness:
        for rate in ROBUSTNESS_MISSING_RATES:
            flags = build_val_missing_flags(len(val_samples), rate, seed + 9000)
            tagged = []
            for s, miss in zip(val_samples, flags):
                sc = dict(s)
                sc["video_missing"] = miss
                tagged.append(sc)
            ds = V2DatasetWithMask(tagged, label_key)
            im_loader = DataLoader(
                ds, batch_size=batch_size, shuffle=False, collate_fn=collate_with_mask,
            )
            tag = f"im{int(rate * 100)}"
            robustness_metrics[tag] = evaluate_proposed(
                model, im_loader, device, num_classes, label_meta, missing_modality="imu",
            )

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if run_profile is None:
        from paths import RUN_PROFILE_R5MLP_V2FP
        run_profile = RUN_PROFILE_R5MLP_V2FP
    tag = f"{stamp}_{method}_{eval_protocol_tag}_{task_tag(task)}_s{seed}_{run_profile}"
    if sample_visual_missing_rate > 0:
        tag += f"_vmtrain{int(sample_visual_missing_rate * 100)}"
    if output_dir is None:
        from paths import PHASE5_RUNS_DIR
        run_dir = PHASE5_RUNS_DIR / tag
    else:
        run_dir = Path(output_dir) / tag
    run_dir.mkdir(parents=True, exist_ok=True)

    result = {
        **label_meta,
        "method": method,
        "variant": variant,
        "best_val_acc": final_metrics.get("accuracy", best_score if task == "binary" else 0.0),
        "best_val_primary_score": best_score,
        "best_round": best_round,
        "val_metrics": final_metrics if not held_out_eval else None,
        "test_metrics": final_metrics if held_out_eval else None,
        "robustness_metrics": robustness_metrics,
        "comm_summary": comm.summary(),
        "round_history": round_history,
        "final_fusion_stats": _collect_fusion_stats(model, eval_loader, device)
        if variant in A4_FUSION_STATS_VARIANTS else {},
    }
    config = {
        "method": method,
        "variant": variant,
        "task": task,
        "protocol_dir": str(protocol_dir),
        "seed": seed,
        "rounds": rounds,
        "batch_size": batch_size,
        "local_epochs": local_epochs,
        "lr": lr,
        "clients_per_round": clients_per_round,
        "num_classes": num_classes,
        "sample_visual_missing_rate": sample_visual_missing_rate,
        "eval_robustness": eval_robustness,
        "eval_imu_robustness": eval_imu_robustness,
        "held_out_eval": held_out_eval,
        "run_profile": run_profile,
        "primary_metric": primary_metric,
        "eval_protocol": eval_protocol_tag,
        "model_version": model_version,
        "descriptor_mode": descriptor_mode,
        "residual_mode": residual_mode,
        "spectral_enabled": descriptor_mode is not None,
        "spectral_align_steps": SPECTRAL_ALIGN_STEPS if descriptor_mode else None,
        "spectral_num_segments": getattr(model, "num_segments", None) if descriptor_mode else None,
        "spectral_segment_length": (
            SPECTRAL_ALIGN_STEPS // getattr(model, "num_segments", SPECTRAL_NUM_SEGMENTS)
        ) if descriptor_mode else None,
        "spectral_fft_length": getattr(model, "spectral_fft_length", None) if descriptor_mode else None,
        "spectral_window": getattr(model, "spectral_window", None) if descriptor_mode else None,
        "spectral_keep_dc": getattr(model, "spectral_keep_dc", None) if descriptor_mode else None,
        "spectral_rfft_bins": (
            getattr(model, "spectral_fft_length", SPECTRAL_SEGMENT_LENGTH) // 2 + 1
        ) if descriptor_mode else None,
        "spectral_descriptor_dim": getattr(model, "spectral_descriptor_dim", None) if descriptor_mode else None,
        **label_meta,
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    comm.save(run_dir / "comm_profile.json")
    return {"run_dir": str(run_dir), "result": result}
