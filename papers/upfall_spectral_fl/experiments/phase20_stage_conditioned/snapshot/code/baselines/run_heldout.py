"""协议 B0/B1 held-out 评估。"""
from __future__ import annotations

import copy
import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from baselines.common.comm_tracker import CommTracker
from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task, task_tag
from baselines.models_fed import FedAvgMultimodal, FedPerMultimodal, merge_fedper_state, split_fedper_state
from baselines.train_federated import (
    V2Dataset,
    build_client_loaders,
    collate,
    evaluate,
    fedavg_round,
    fedper_round,
    load_v2_samples,
    local_train,
    set_seed,
)
from paths import DATA_DIR, PHASE5_RUNS_DIR, heldout_protocol_dir

# B1 统一适配预算（阶段 0 锁定）
B1_ADAPT_EPOCHS = 10
B1_ADAPT_LR = 1e-4
B1_ADAPT_BATCH = 4


def _protocol_path(eval_protocol: str, fold: int) -> Path:
    return DATA_DIR / heldout_protocol_dir(eval_protocol, fold)


def _save_run(
    run_dir: Path,
    *,
    method: str,
    eval_protocol: str,
    fold: int,
    seed: int,
    result: dict,
    config: dict,
    comm: CommTracker | None = None,
) -> dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    if comm is not None:
        comm.save(run_dir / "comm_profile.json")
    else:
        with open(run_dir / "comm_profile.json", "w", encoding="utf-8") as f:
            json.dump({"rounds": [], "summary": {}}, f)
    return {"run_dir": str(run_dir), "result": result}


def run_heldout_b0(
    method: str,
    fold: int,
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 5,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    clients_per_round: int = 12,
    output_dir: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """B0：12 人训练，3 人零样本测试（无适配）。"""
    if method not in ("fedavg", "fedper"):
        raise ValueError(f"B0 主表暂支持 fedavg/fedper，收到: {method}")
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proto = _protocol_path("heldout_b0", fold)
    train_samples = load_v2_samples(proto, "train")
    test_samples = load_v2_samples(proto, "test")
    num_clients = max((s["client_id"] for s in train_samples), default=-1) + 1
    client_loaders = build_client_loaders(train_samples, num_clients, batch_size, label_key)
    test_loader = DataLoader(V2Dataset(test_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate)
    active = [i for i, ld in enumerate(client_loaders) if ld is not None]
    comm = CommTracker()

    if method == "fedavg":
        model = FedAvgMultimodal(num_classes=num_classes).to(device)
        for r in range(rounds):
            comm.start_round(r + 1)
            picked = random.sample(active, min(clients_per_round, len(active)))
            comm.set_selected_clients(picked)
            model = fedavg_round(model, client_loaders, picked, device, local_epochs, lr, comm)
            comm.end_round()
            if not quiet:
                print(f"[b0/fedavg] fold={fold} round {r+1}")
        test_m = evaluate(model, test_loader, device, num_classes, label_meta)
    else:
        base = FedPerMultimodal(num_classes=num_classes)
        global_enc, _ = split_fedper_state(base)
        local_heads = {cid: copy.deepcopy(split_fedper_state(copy.deepcopy(base))[1]) for cid in active}
        for r in range(rounds):
            comm.start_round(r + 1)
            picked = random.sample(active, min(clients_per_round, len(active)))
            comm.set_selected_clients(picked)
            global_enc, local_heads = fedper_round(
                global_enc, local_heads, client_loaders, picked, device, num_classes, local_epochs, lr, comm,
            )
            comm.end_round()
        merged = merge_fedper_state(global_enc, local_heads[active[0]])
        model = FedPerMultimodal(num_classes=num_classes).to(device)
        model.load_state_dict(merged)
        test_m = evaluate(model, test_loader, device, num_classes, label_meta)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_{method}_heldout_b0_{task_tag(task)}_s{seed}_f{fold}"
    run_dir = (output_dir or PHASE5_RUNS_DIR) / tag
    result = {
        **label_meta,
        "method": method,
        "eval_protocol": "heldout_b0",
        "fold": fold,
        "test_metrics": test_m,
        "comm_summary": comm.summary(),
        "note": "fedper 使用训练客户端头初始化，非 B0 主表推荐配置" if method == "fedper" else None,
    }
    config = {
        "method": method,
        "task": task,
        "eval_protocol": "heldout_b0",
        "fold": fold,
        "seed": seed,
        "rounds": rounds,
        **label_meta,
    }
    return _save_run(run_dir, method=method, eval_protocol="heldout_b0", fold=fold, seed=seed, result=result, config=config, comm=comm)


def _b1_head_only_adapt(model: FedPerMultimodal, adapt_loader, device) -> FedPerMultimodal:
    """B1 Head-only：仅更新 fusion 分类头。"""
    model.to(device)
    local_train(
        model, adapt_loader, device, B1_ADAPT_EPOCHS, B1_ADAPT_LR,
        trainable_filter=lambda n: n.startswith("fusion."),
    )
    return model


def run_heldout_b1(
    method: str,
    fold: int,
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 5,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    clients_per_round: int = 12,
    adapt_scope: str = "head_only",
    output_dir: Path | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """B1：12 人联邦训练，held-out 受试者 T1 适配，T3 测试。"""
    if method not in ("fedper",):
        raise ValueError(f"B1 主表暂支持 fedper，收到: {method}")
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proto = _protocol_path("heldout_b1", fold)
    train_samples = load_v2_samples(proto, "train")
    adapt_samples = load_v2_samples(proto, "adapt")
    test_samples = load_v2_samples(proto, "test")
    num_clients = max((s["client_id"] for s in train_samples), default=-1) + 1
    client_loaders = build_client_loaders(train_samples, num_clients, batch_size, label_key)
    active = [i for i, ld in enumerate(client_loaders) if ld is not None]
    comm = CommTracker()

    base = FedPerMultimodal(num_classes=num_classes)
    global_enc, _ = split_fedper_state(base)
    local_heads = {cid: copy.deepcopy(split_fedper_state(copy.deepcopy(base))[1]) for cid in active}
    for r in range(rounds):
        comm.start_round(r + 1)
        picked = random.sample(active, min(clients_per_round, len(active)))
        global_enc, local_heads = fedper_round(
            global_enc, local_heads, client_loaders, picked, device, num_classes, local_epochs, lr, comm,
        )
        comm.end_round()
        if not quiet:
            print(f"[b1/fedper] fold={fold} round {r+1}")

    # 按 held-out 受试者分组适配
    by_subject: dict[int, list] = {}
    for s in adapt_samples:
        by_subject.setdefault(s["client_id"], []).append(s)
    test_by_subject: dict[int, list] = {}
    for s in test_samples:
        test_by_subject.setdefault(s["client_id"], []).append(s)

    per_subject_test = {}
    all_yt, all_yp, all_pr = [], [], []
    for sid, adapt_s in by_subject.items():
        model = FedPerMultimodal(num_classes=num_classes).to(device)
        model.load_state_dict(merge_fedper_state(global_enc, local_heads[active[0]]))
        adapt_loader = DataLoader(V2Dataset(adapt_s, label_key), batch_size=B1_ADAPT_BATCH, shuffle=True, collate_fn=collate)
        if adapt_scope == "head_only":
            model = _b1_head_only_adapt(model, adapt_loader, device)
        else:
            local_train(model, adapt_loader, device, B1_ADAPT_EPOCHS, B1_ADAPT_LR)
        test_s = test_by_subject.get(sid, [])
        if not test_s:
            continue
        test_loader = DataLoader(V2Dataset(test_s, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate)
        tm = evaluate(model, test_loader, device, num_classes, label_meta)
        per_subject_test[str(sid)] = tm

    # 聚合测试指标
    for sid, test_s in test_by_subject.items():
        test_loader = DataLoader(V2Dataset(test_s, label_key), batch_size=batch_size, shuffle=False, collate_fn=collate)
        model = FedPerMultimodal(num_classes=num_classes).to(device)
        model.load_state_dict(merge_fedper_state(global_enc, local_heads[active[0]]))
        adapt_loader = DataLoader(V2Dataset(by_subject.get(sid, []), label_key), batch_size=B1_ADAPT_BATCH, shuffle=True, collate_fn=collate)
        model = _b1_head_only_adapt(model, adapt_loader, device)
        model.eval()
        with torch.no_grad():
            for imu, camera, y in test_loader:
                imu, camera = imu.to(device), camera.to(device)
                logits = model(imu, camera)
                prob = torch.softmax(logits, 1)
                all_yt.extend(y.tolist())
                all_yp.extend(logits.argmax(1).cpu().tolist())
                all_pr.extend(prob.cpu().numpy())
    import numpy as np
    agg_test_m = compute_metrics(all_yt, all_yp, np.array(all_pr), num_classes=num_classes, label_meta=label_meta)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_{method}_heldout_b1_{task_tag(task)}_s{seed}_f{fold}"
    run_dir = (output_dir or PHASE5_RUNS_DIR) / tag
    result = {
        **label_meta,
        "method": method,
        "eval_protocol": "heldout_b1",
        "fold": fold,
        "adapt_scope": adapt_scope,
        "adapt_epochs": B1_ADAPT_EPOCHS,
        "adapt_lr": B1_ADAPT_LR,
        "test_metrics": agg_test_m,
        "per_subject_test": per_subject_test,
        "comm_summary": comm.summary(),
    }
    config = {
        "method": method,
        "task": task,
        "eval_protocol": "heldout_b1",
        "fold": fold,
        "seed": seed,
        "adapt_scope": adapt_scope,
        **label_meta,
    }
    return _save_run(run_dir, method=method, eval_protocol="heldout_b1", fold=fold, seed=seed, result=result, config=config, comm=comm)
