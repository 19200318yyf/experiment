"""TinyCFL-adapted-MLP 联邦训练入口。"""
from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from baselines.common.comm_tracker import CommTracker
from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task, task_tag
from baselines.tinycfl.aggregation import aggregate_round, merge_global_into, split_global_local
from baselines.tinycfl.losses_tinycfl import compute_tinycfl_losses, empty_loss_dict, losses_to_float
from baselines.tinycfl.models_tinycfl import TinyCFLGlobal, TinyCFLModalityStack, stack_state_without_frontend
from baselines.train_federated import V2Dataset, build_client_loaders, collate, load_v2_samples, set_seed
from paths import PHASE5_DIR, PHASE5_RUNS_DIR

DEFAULT_CLIENT_MODALITIES = {i: ("imu" if i < 8 else "video") for i in range(15)}
VARIANT_MAP = {
    "tinycfl_v0": "v0",
    "tinycfl_v1": "v1",
    "tinycfl_v2": "v2",
    "tinycfl_full": "full",
}


FRONTEND_PRETRAIN_SEED = 42


def resolve_ckpt_paths(
    ckpt_dir: Path,
    task: str,
    *,
    frontend_seed: int = FRONTEND_PRETRAIN_SEED,
) -> tuple[Path, Path]:
    """前端 checkpoint 与联邦训练 seed 解耦，默认共用 s42 预训练权重。"""
    imu_p = ckpt_dir / f"imu_encoder_{task}_dev_s{frontend_seed}.pt"
    vid_p = ckpt_dir / f"video_encoder_{task}_dev_s{frontend_seed}.pt"
    if not imu_p.exists() or not vid_p.exists():
        raise FileNotFoundError(
            f"缺少前端 checkpoint，请先运行 pretrain_frontend.py（frontend_seed={frontend_seed}）：\n"
            f"  {imu_p}\n  {vid_p}"
        )
    return imu_p, vid_p


def load_frontend_sd(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def build_models(num_classes, device, imu_fe, vid_fe):
    global_m = TinyCFLGlobal(num_classes=num_classes).to(device)
    imu_stack = TinyCFLModalityStack("imu", num_classes=num_classes).to(device)
    vid_stack = TinyCFLModalityStack("video", num_classes=num_classes).to(device)
    imu_stack.frontend.load_pretrained(imu_fe)
    vid_stack.frontend.load_pretrained(vid_fe)
    return global_m, imu_stack, vid_stack


def client_local_train(
    global_m, stack, loader, device, modality, variant, local_epochs, lr, optimizer_name,
):
    g = copy.deepcopy(global_m)
    s = copy.deepcopy(stack)
    g.train()
    s.train()
    params = list(g.parameters()) + [p for n, p in s.named_parameters() if not n.startswith("frontend.")]
    if optimizer_name == "sgd":
        mod_lr = 5e-4 if modality == "imu" else 0.125
        opt = torch.optim.SGD(params, lr=mod_lr, momentum=0.9, weight_decay=1e-5)
    else:
        opt = torch.optim.Adam(params, lr=lr)
    loss_acc = empty_loss_dict()
    n_batches = 0
    for _ in range(local_epochs):
        for imu, camera, y in loader:
            x = imu.to(device) if modality == "imu" else camera.to(device)
            y = y.to(device)
            opt.zero_grad()
            out = s(x, g.c_com, g.d_diff, grl_lambda=1.0)
            parts = compute_tinycfl_losses(
                out, y, s.modality_id, g.c_com, s.c_ex_modality, g.d_diff, variant, device,
            )
            parts["loss_total"].backward()
            opt.step()
            for k, v in losses_to_float(parts).items():
                loss_acc[k] = loss_acc.get(k, 0.0) + v
            n_batches += 1
    if n_batches:
        for k in loss_acc:
            loss_acc[k] /= n_batches
    full_sd = {}
    full_sd.update({f"c_com.{k}": v for k, v in g.c_com.state_dict().items()})
    full_sd.update({f"d_diff.{k}": v for k, v in g.d_diff.state_dict().items()})
    full_sd.update(stack_state_without_frontend(s))
    return full_sd, loss_acc


def _mean_metrics(a: dict, b: dict) -> dict:
    keys = set(a.keys()) | set(b.keys())
    out = {}
    for k in keys:
        if k in ("confusion_matrix", "task", "label_schema", "label_key", "num_classes", "positive_class", "positive_label"):
            continue
        va, vb = a.get(k), b.get(k)
        if va is None and vb is None:
            continue
        if va is None:
            out[k] = vb
        elif vb is None:
            out[k] = va
        elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            out[k] = (va + vb) / 2.0
        else:
            out[k] = va
    out["task"] = a.get("task", b.get("task"))
    out["label_schema"] = a.get("label_schema", b.get("label_schema"))
    out["label_key"] = a.get("label_key", b.get("label_key"))
    out["num_classes"] = a.get("num_classes", b.get("num_classes"))
    return out


def evaluate_tinycfl(global_m, imu_stack, vid_stack, loader, device, num_classes, label_meta):
    if loader is None or len(loader.dataset) == 0:
        empty = compute_metrics([], [], num_classes=num_classes, label_meta=label_meta)
        return empty, empty, empty

    global_m.eval()
    imu_stack.eval()
    vid_stack.eval()
    yt, pred_imu, pred_vid, pred_ens = [], [], [], []
    prob_imu, prob_vid, prob_ens = [], [], []

    with torch.no_grad():
        for imu, camera, y in loader:
            imu, camera = imu.to(device), camera.to(device)
            _, zc_i, _ = imu_stack.forward_features(imu)
            _, zc_v, _ = vid_stack.forward_features(camera)
            li = global_m.c_com(zc_i)
            lv = global_m.c_com(zc_v)
            le = (li + lv) / 2.0
            yt.extend(y.tolist())
            pred_imu.extend(li.argmax(1).cpu().tolist())
            pred_vid.extend(lv.argmax(1).cpu().tolist())
            pred_ens.extend(le.argmax(1).cpu().tolist())
            prob_imu.extend(torch.softmax(li, 1).cpu().numpy())
            prob_vid.extend(torch.softmax(lv, 1).cpu().numpy())
            prob_ens.extend(torch.softmax(le, 1).cpu().numpy())

    m_imu = compute_metrics(yt, pred_imu, np.array(prob_imu), num_classes=num_classes, label_meta=label_meta)
    m_vid = compute_metrics(yt, pred_vid, np.array(prob_vid), num_classes=num_classes, label_meta=label_meta)
    m_ens = compute_metrics(yt, pred_ens, np.array(prob_ens), num_classes=num_classes, label_meta=label_meta)
    return m_imu, m_vid, m_ens


def apply_state(global_m, imu_stack, vid_stack, global_sd, imu_sd, video_sd):
    c_sd = {k.replace("c_com.", ""): v for k, v in global_sd.items() if k.startswith("c_com.")}
    d_sd = {k.replace("d_diff.", ""): v for k, v in global_sd.items() if k.startswith("d_diff.")}
    global_m.c_com.load_state_dict(c_sd)
    global_m.d_diff.load_state_dict(d_sd)
    imu_stack.load_state_dict({**imu_sd, **imu_stack.frontend.state_dict()}, strict=False)
    vid_stack.load_state_dict({**video_sd, **vid_stack.frontend.state_dict()}, strict=False)


def run_tinycfl(
    protocol_dir: Path,
    method: str,
    *,
    task: str = "binary",
    seed: int = 42,
    rounds: int = 100,
    batch_size: int = 4,
    local_epochs: int = 3,
    lr: float = 0.001,
    optimizer: str = "adam",
    frontend_ckpt_dir: Path | None = None,
    client_modalities: dict[int, str] | None = None,
    output_dir: Path | None = None,
    quiet: bool = False,
    run_profile: str | None = None,
    eval_split: str = "val",
    selection_metric: str = "macro_f1",
    inner_val_trial: int | None = None,
    num_clients: int = 15,
) -> dict:
    variant = VARIANT_MAP.get(method, "full")
    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    mods = client_modalities or DEFAULT_CLIENT_MODALITIES
    ckpt_dir = frontend_ckpt_dir or (PHASE5_DIR / "checkpoints" / "tinycfl_frontend")
    imu_ckpt, vid_ckpt = resolve_ckpt_paths(ckpt_dir, task, frontend_seed=FRONTEND_PRETRAIN_SEED)

    from baselines.protocol_utils import split_inner_val

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = load_v2_samples(protocol_dir, "train")
    eval_samples = load_v2_samples(protocol_dir, eval_split)
    if inner_val_trial is not None:
        train_samples, select_samples = split_inner_val(train_samples, int(inner_val_trial))
    elif eval_split == "val":
        select_samples = eval_samples
    else:
        select_samples = load_v2_samples(protocol_dir, "val")
    client_loaders = build_client_loaders(train_samples, num_clients, batch_size, label_key)
    select_loader = DataLoader(V2Dataset(select_samples, label_key), batch_size=batch_size, collate_fn=collate) if select_samples else None
    eval_loader = DataLoader(V2Dataset(eval_samples, label_key), batch_size=batch_size, collate_fn=collate)

    imu_fe = load_frontend_sd(imu_ckpt)
    vid_fe = load_frontend_sd(vid_ckpt)
    global_m, imu_stack, vid_stack = build_models(num_classes, device, imu_fe, vid_fe)

    global_sd = {}
    global_sd.update({f"c_com.{k}": v.cpu() for k, v in global_m.c_com.state_dict().items()})
    global_sd.update({f"d_diff.{k}": v.cpu() for k, v in global_m.d_diff.state_dict().items()})
    imu_sd = {k: v.cpu() for k, v in stack_state_without_frontend(imu_stack).items()}
    video_sd = {k: v.cpu() for k, v in stack_state_without_frontend(vid_stack).items()}

    comm = CommTracker()
    round_history = []
    best_score, best_state, best_round = -1.0, None, 0

    imu_clients = [cid for cid, m in mods.items() if m == "imu" and client_loaders[cid]]
    video_clients = [cid for cid, m in mods.items() if m == "video" and client_loaders[cid]]

    for r in range(rounds):
        comm.start_round(r + 1)
        apply_state(global_m, imu_stack, vid_stack, global_sd, imu_sd, video_sd)
        imu_updates, video_updates = [], []
        imu_counts, video_counts = [], []
        round_loss = empty_loss_dict()

        for cid in imu_clients:
            sd, la = client_local_train(
                global_m, imu_stack, client_loaders[cid], device, "imu", variant,
                local_epochs, lr, optimizer,
            )
            imu_updates.append({k: v.cpu() for k, v in sd.items()})
            imu_counts.append(len(client_loaders[cid].dataset))
            for k, v in la.items():
                round_loss[k] += v

        for cid in video_clients:
            sd, la = client_local_train(
                global_m, vid_stack, client_loaders[cid], device, "video", variant,
                local_epochs, lr, optimizer,
            )
            video_updates.append({k: v.cpu() for k, v in sd.items()})
            video_counts.append(len(client_loaders[cid].dataset))
            for k, v in la.items():
                round_loss[k] += v

        n_trains = len(imu_clients) + len(video_clients)
        if n_trains:
            for k in round_loss:
                round_loss[k] /= n_trains

        global_sd, imu_sd, video_sd = aggregate_round(
            global_sd, imu_sd, video_sd,
            imu_updates, video_updates, imu_counts, video_counts,
        )
        apply_state(global_m, imu_stack, vid_stack, global_sd, imu_sd, video_sd)
        m_imu, m_vid, m_ens = evaluate_tinycfl(global_m, imu_stack, vid_stack, select_loader, device, num_classes, label_meta)
        score = float(m_ens.get(selection_metric, m_ens.get("accuracy", 0.0)))
        rec = comm.end_round()
        rec.update(round_loss)
        rec["val_accuracy"] = float(m_ens.get("accuracy", 0.0))
        rec["val_macro_f1"] = float(m_ens.get("macro_f1", 0.0))
        rec["selection_score"] = score
        round_history.append(rec)
        if select_loader is not None and score > best_score:
            best_score = score
            best_round = r + 1
            best_state = (copy.deepcopy(global_sd), copy.deepcopy(imu_sd), copy.deepcopy(video_sd))
        if not quiet:
            print(f"[{method}] round {r+1} ens_{selection_metric}={score:.2f}")

    if best_state:
        apply_state(global_m, imu_stack, vid_stack, *best_state)
    m_imu, m_vid, m_ens = evaluate_tinycfl(global_m, imu_stack, vid_stack, eval_loader, device, num_classes, label_meta)
    m_mean = _mean_metrics(m_imu, m_vid)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    profile_suffix = f"_{run_profile}" if run_profile else ""
    run_dir = (output_dir or PHASE5_RUNS_DIR) / f"{stamp}_{method}_{eval_split}_{task_tag(task)}_s{seed}{profile_suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)

    result = {
        **label_meta,
        "method": "tinycfl_adapted_mlp",
        "variant": variant,
        "primary_eval": "ensemble",
        "best_val_score": best_score,
        "best_round": best_round if select_loader is not None else rounds,
        "val_metrics_imu": m_imu if eval_split == "val" else None,
        "val_metrics_video": m_vid if eval_split == "val" else None,
        "val_metrics_modality_mean": m_mean if eval_split == "val" else None,
        "val_metrics_ens": m_ens if eval_split == "val" else None,
        f"{eval_split}_metrics": m_ens,
        "val_metrics": m_ens if eval_split == "val" else m_ens,
        "round_history": round_history,
        "comm_summary": comm.summary(),
    }
    config = {
        "method": method,
        "method_label": "tinycfl_adapted_mlp",
        "variant": variant,
        "task": task,
        "protocol_dir": str(protocol_dir),
        "seed": seed,
        "rounds": rounds,
        "batch_size": batch_size,
        "local_epochs": local_epochs,
        "lr": lr,
        "optimizer": optimizer,
        "frontend_mode": "frozen",
        "frontend_source": "pretrained_singlemodal_fedavg",
        "frontend_pretrain_seed": FRONTEND_PRETRAIN_SEED,
        "frontend_checkpoint_imu": str(imu_ckpt),
        "frontend_checkpoint_video": str(vid_ckpt),
        "primary_eval": "modality_mean",
        "client_modalities": mods,
        **label_meta,
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    comm.save(run_dir / "comm_profile.json")
    torch.save(
        {
            "global": {key: value.cpu() for key, value in global_m.state_dict().items()},
            "imu_stack": {key: value.cpu() for key, value in imu_stack.state_dict().items()},
            "vid_stack": {key: value.cpu() for key, value in vid_stack.state_dict().items()},
        },
        run_dir / "model.pt",
    )
    return {"run_dir": str(run_dir), "result": result}
