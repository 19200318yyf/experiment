"""Proposed 轨道训练入口（A0–A3，dev 仅用 Val，final 保留最后一轮）。"""
from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import ConcatDataset, DataLoader

CODE_DIR = Path(__file__).resolve().parent
TOOLS_DIR = CODE_DIR.parent / "tools"
FLFD_DIR = CODE_DIR.parent / "flfd"
for p in (str(CODE_DIR), str(TOOLS_DIR), str(FLFD_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from constants import (
    ALL_SUBJECTS,
    BATCH_SIZE,
    CLIENTS_PER_ROUND,
    FEDPROX_MU,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    MULTICLASS_ROUNDS,
    NUM_CLASSES_BINARY,
    NUM_CLASSES_MULTICLASS,
)
from dataset import ProposedDataset
from fed_aggregate import compute_client_update_norms, fedavg_aggregate
from fusion_models import build_fusion_model
from paths import DATA_DIR, EXPERIMENTS_DIR, PROTOCOL_DEV, PROTOCOL_FINAL

TRAINER_VERSION = "v2_correct_aggregation"
MODEL_VERSION = "linear_fair_table_v1"
GATE_VARIANTS = frozenset({"A1", "A1V", "A1I", "A1L", "A1LI", "A2", "A3", "A4"})


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_multimodal(model, loader, device):
    if loader is None:
        return {"accuracy": 0.0, "loss": 0.0, "n": 0}
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch_x, y in loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            y = y.to(device)
            logits = model((imu, camera))
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += logits.argmax(1).eq(y).sum().item()
            total += y.size(0)
    return {"accuracy": 100.0 * correct / max(total, 1), "loss": loss_sum / max(total, 1), "n": total}


def evaluate_detailed(model, loader, device, num_classes: int) -> dict:
    """返回准确率、宏平均指标、混淆矩阵与逐样本预测。"""
    if loader is None:
        return {
            "accuracy": 0.0,
            "loss": 0.0,
            "n": 0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "confusion_matrix": [],
            "predictions": [],
        }
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    loss_sum = 0.0
    total = 0
    sample_idx = 0
    with torch.no_grad():
        for batch_x, y in loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            y = y.to(device)
            logits = model((imu, camera))
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            preds = logits.argmax(1)
            for t, p in zip(y.cpu().tolist(), preds.cpu().tolist()):
                y_true.append(int(t))
                y_pred.append(int(p))
                sample_idx += 1
            total += y.size(0)
    labels = list(range(num_classes))
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels)
    return {
        "accuracy": 100.0 * (y_true_arr == y_pred_arr).mean(),
        "loss": loss_sum / max(total, 1),
        "n": total,
        "macro_precision": 100.0 * precision_score(
            y_true_arr, y_pred_arr, average="macro", zero_division=0, labels=labels
        ),
        "macro_recall": 100.0 * recall_score(
            y_true_arr, y_pred_arr, average="macro", zero_division=0, labels=labels
        ),
        "macro_f1": 100.0 * f1_score(
            y_true_arr, y_pred_arr, average="macro", zero_division=0, labels=labels
        ),
        "confusion_matrix": cm.tolist(),
        "predictions": [
            {"index": i, "true_label": t, "pred_label": p}
            for i, (t, p) in enumerate(zip(y_true, y_pred))
        ],
    }


def _metrics_summary(metrics: dict) -> dict:
    """从详细评估结果提取可写入 result.json 的摘要（不含 predictions）。"""
    return {k: v for k, v in metrics.items() if k != "predictions"}


def save_eval_artifacts(run_dir: Path, split: str, metrics: dict) -> None:
    """保存逐样本预测与混淆矩阵。"""
    preds = metrics.get("predictions", [])
    if preds:
        with open(run_dir / f"{split}_predictions.json", "w", encoding="utf-8") as f:
            json.dump(preds, f, indent=2, ensure_ascii=False)
    cm = metrics.get("confusion_matrix")
    if cm:
        with open(run_dir / f"{split}_confusion_matrix.json", "w", encoding="utf-8") as f:
            json.dump({"labels": list(range(len(cm))), "matrix": cm}, f, indent=2, ensure_ascii=False)


def compute_train_loss(model, loader, device):
    if loader is None:
        return 0.0
    model.eval()
    loss_sum = 0.0
    total = 0
    with torch.no_grad():
        for batch_x, y in loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            y = y.to(device)
            loss_sum += F.cross_entropy(model((imu, camera)), y, reduction="sum").item()
            total += y.size(0)
    return loss_sum / max(total, 1)


def collect_fusion_stats(model, loader, device) -> dict:
    """在 eval 模式下从一个 val batch 采集 gate / 频域残差统计。"""
    if loader is None:
        return {}
    core = model.core if hasattr(model, "core") else model
    if not hasattr(core, "forward") or not callable(getattr(core, "forward")):
        return {}
    try:
        batch = next(iter(loader))
    except StopIteration:
        return {}
    batch_x = batch[0]
    imu, camera = batch_x[0].to(device), batch_x[1].to(device)
    core.eval()
    with torch.no_grad():
        out = core(imu, camera, collect_stats=True)
    if isinstance(out, tuple) and len(out) == 2:
        return out[1]
    return {}


def collect_spectral_params(model) -> dict[str, float]:
    core = model.core if hasattr(model, "core") else model
    out = {}
    for name, param in core.named_parameters():
        if name.startswith("alpha") or name.startswith("raw_beta") or name.startswith("raw_gamma"):
            out[name] = param.detach().item()
    if hasattr(core, "bounded_beta"):
        out["beta"] = core.bounded_beta().detach().item()
    if hasattr(core, "gate_core") and hasattr(core.gate_core, "bounded_gamma"):
        out["gamma"] = core.gate_core.bounded_gamma().detach().item()
    return out


def collect_spectral_grads(model) -> dict[str, float]:
    core = model.core if hasattr(model, "core") else model
    out = {}
    for name, param in core.named_parameters():
        if (name.startswith("alpha") or name.startswith("raw_beta")) and param.grad is not None:
            out[f"{name}_grad"] = param.grad.detach().item()
    return out


def load_samples(protocol: str, split: str) -> list:
    path = DATA_DIR / protocol / "proposed" / f"{split}.pkl"
    if not path.exists():
        return []
    with open(path, "rb") as f:
        return pickle.load(f)


def proposed_collate(batch):
    imu = torch.stack([b[0] for b in batch])
    camera = torch.stack([b[1] for b in batch])
    y = torch.stack([b[2] for b in batch])
    return (imu, camera), y


def build_client_loaders(train_samples, val_samples, label_key, batch_size):
    by_client = {i: [] for i in range(len(ALL_SUBJECTS))}
    for s in train_samples:
        by_client[s["client_id"]].append(s)
    client_loaders = []
    for cid in range(len(ALL_SUBJECTS)):
        if by_client[cid]:
            ds = ProposedDataset(by_client[cid], label_key)
            client_loaders.append(DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=proposed_collate))
        else:
            client_loaders.append(None)
    val_loader = None
    if val_samples:
        val_loader = DataLoader(ProposedDataset(val_samples, label_key), batch_size=batch_size, shuffle=False, collate_fn=proposed_collate)
    return client_loaders, val_loader


class MultimodalModelAdapter(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x):
        imu, camera = x
        return self.core(imu, camera)


def _local_train(model, loader, optimizer, device, local_epochs, global_state=None, fedprox_mu=0.0):
    model.train()
    for _ in range(local_epochs):
        for batch_x, y in loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            y = y.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model((imu, camera)), y)
            if fedprox_mu > 0 and global_state is not None:
                prox = sum(((p - global_state[n]) ** 2).sum() for n, p in model.named_parameters())
                loss = loss + (fedprox_mu / 2.0) * prox
            loss.backward()
            optimizer.step()


def _maybe_save_best(use_val, val_metrics, model, best_acc, best_state, best_round, round_idx):
    if use_val and val_metrics["accuracy"] > best_acc:
        return val_metrics["accuracy"], {k: v.cpu().clone() for k, v in model.state_dict().items()}, round_idx + 1
    return best_acc, best_state, best_round


def _round_record(
    round_idx: int,
    train_loss: float,
    val_metrics: dict,
    fusion_stats: dict,
    alpha_params: dict,
    alpha_grads: dict,
    fed_meta: dict | None = None,
) -> dict:
    rec = {
        "round": round_idx + 1,
        "train_loss": train_loss,
        "val_loss": val_metrics.get("loss", 0.0),
        "val_accuracy": val_metrics.get("accuracy", 0.0),
        "fusion_stats": fusion_stats,
        "alpha": alpha_params,
        "alpha_grad": alpha_grads,
    }
    if fed_meta:
        rec.update(fed_meta)
    return rec


def train_loop(args):
    protocol = PROTOCOL_DEV if args.protocol == "dev" else PROTOCOL_FINAL
    label_key = "multiclass_label" if args.task == "multiclass" else "binary_label"
    num_classes = NUM_CLASSES_MULTICLASS if args.task == "multiclass" else NUM_CLASSES_BINARY
    train_samples = load_samples(protocol, "train")
    val_samples = load_samples(protocol, "val") if args.protocol == "dev" else []
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    core = build_fusion_model(args.variant, num_classes).to(device)
    model = MultimodalModelAdapter(core)

    client_loaders, val_loader = build_client_loaders(train_samples, val_samples, label_key, args.batch_size)
    rounds = args.rounds or MULTICLASS_ROUNDS
    optimizer_ctor = lambda m: torch.optim.Adam(m.parameters(), lr=args.lr)
    use_val = val_loader is not None

    datasets = [ld.dataset for ld in client_loaders if ld is not None]
    full_train_loader = DataLoader(
        ConcatDataset(datasets), batch_size=args.batch_size, shuffle=False, collate_fn=proposed_collate
    ) if datasets else None

    best_acc = -1.0
    best_state = None
    best_round = rounds if not use_val else 0
    round_history: list[dict] = []

    if args.algorithm == "centralized":
        train_loader = DataLoader(
            ConcatDataset(datasets), batch_size=args.batch_size, shuffle=True, collate_fn=proposed_collate
        )
        optimizer = optimizer_ctor(model)
        for r in range(rounds):
            _local_train(model, train_loader, optimizer, device, args.local_epochs)
            val_metrics = evaluate_multimodal(model, val_loader, device) if use_val else {}
            train_loss = compute_train_loss(model, full_train_loader, device)
            fusion_stats = collect_fusion_stats(model, val_loader, device) if args.variant in GATE_VARIANTS else {}
            round_history.append(_round_record(
                r, train_loss, val_metrics, fusion_stats,
                collect_spectral_params(model), collect_spectral_grads(model),
            ))
            if not args.quiet and use_val:
                print(f"[proposed/{args.variant}] round {r+1} val_acc={val_metrics['accuracy']:.4f}")
            best_acc, best_state, best_round = _maybe_save_best(
                use_val, val_metrics, model, best_acc, best_state, best_round, r
            )
    else:
        active = [i for i, ld in enumerate(client_loaders) if ld is not None]
        global_model = copy.deepcopy(model)
        for r in range(rounds):
            picked = random.sample(active, min(args.clients_per_round, len(active)))
            selected = [(cid, len(client_loaders[cid].dataset)) for cid in picked]
            sample_counts = [ns for _, ns in selected]
            global_state = {n: p.detach().clone() for n, p in global_model.named_parameters()}
            local_models = []

            for cid, n_samples in selected:
                local = copy.deepcopy(global_model)
                opt = optimizer_ctor(local)
                loader = client_loaders[cid]
                mu = args.fedprox_mu if args.algorithm == "fedprox" else 0.0
                _local_train(local, loader, opt, device, args.local_epochs, global_state=global_state, fedprox_mu=mu)
                local_models.append(local)

            update_stats = compute_client_update_norms(global_model, local_models)
            weights = fedavg_aggregate(global_model, local_models, sample_counts)
            model = global_model

            val_metrics = evaluate_multimodal(model, val_loader, device) if use_val else {}
            train_loss = compute_train_loss(model, full_train_loader, device)
            fusion_stats = collect_fusion_stats(model, val_loader, device) if args.variant in GATE_VARIANTS else {}
            fed_meta = {
                "aggregation_weight_sum": float(sum(weights)),
                "picked_clients": [cid for cid, _ in selected],
                **update_stats,
            }
            round_history.append(_round_record(
                r, train_loss, val_metrics, fusion_stats,
                collect_spectral_params(model), collect_spectral_grads(model), fed_meta,
            ))

            if not args.quiet and use_val:
                print(f"[proposed/{args.algorithm}/{args.variant}] round {r+1} val_acc={val_metrics['accuracy']:.4f}")
            best_acc, best_state, best_round = _maybe_save_best(
                use_val, val_metrics, model, best_acc, best_state, best_round, r
            )

    if use_val and best_state is not None:
        model.load_state_dict(best_state)

    eval_split = "val" if args.protocol == "dev" else "test"
    eval_samples = load_samples(protocol, eval_split)
    eval_loader = (
        DataLoader(ProposedDataset(eval_samples, label_key), batch_size=args.batch_size, shuffle=False, collate_fn=proposed_collate)
        if eval_samples else None
    )

    save_artifacts = getattr(args, "save_artifacts", False)
    if save_artifacts:
        val_detailed = evaluate_detailed(model, val_loader, device, num_classes) if use_val else {}
        eval_detailed = evaluate_detailed(model, eval_loader, device, num_classes)
        eval_metrics = _metrics_summary(eval_detailed)
    else:
        val_detailed = {}
        eval_metrics = evaluate_multimodal(model, eval_loader, device)

    result = {
        "best_val_acc": best_acc if use_val else None,
        "best_round": best_round,
        f"{eval_split}_metrics": eval_metrics,
        "trainer_version": TRAINER_VERSION,
        "model_version": MODEL_VERSION,
        "round_history": round_history,
        "final_fusion_stats": collect_fusion_stats(model, val_loader, device) if args.variant in GATE_VARIANTS else {},
        "final_spectral_params": collect_spectral_params(model),
    }
    if save_artifacts and use_val:
        result["best_val_metrics"] = _metrics_summary(val_detailed)
        result["gate_mean"] = result["final_fusion_stats"].get("gate_mean")
        result["gate_std"] = result["final_fusion_stats"].get("gate_std")
    config = vars(args).copy()
    config["trainer_version"] = TRAINER_VERSION
    config["model_version"] = MODEL_VERSION
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_{args.phase}_{args.variant}_{args.algorithm}_s{args.seed}"
    run_dir = Path(args.output_dir or (EXPERIMENTS_DIR / args.phase / "runs" / tag))
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if save_artifacts:
        if use_val and val_detailed:
            save_eval_artifacts(run_dir, "val", val_detailed)
        if eval_detailed:
            save_eval_artifacts(run_dir, eval_split, eval_detailed)
    if (getattr(args, "save_checkpoint", False) or save_artifacts) and best_state is not None:
        torch.save(best_state, run_dir / "best_model.pt")
    if not args.quiet:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="phase3_fusion_models")
    parser.add_argument("--protocol", choices=["dev", "final"], default="dev")
    parser.add_argument("--task", choices=["multiclass", "binary"], default="multiclass")
    parser.add_argument(
        "--variant",
        choices=[
            "A0", "A0L", "A0LMD", "A1", "A1V", "A1I", "A1L", "A1LMD", "A1LI", "A1LIMD", "A4ILMD",
            "A2", "A3", "A4", "IMU", "IMUL", "VIDEO", "VIDEOL",
        ],
        default="A3",
    )
    parser.add_argument("--algorithm", choices=["centralized", "fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--clients-per-round", type=int, default=CLIENTS_PER_ROUND)
    parser.add_argument("--fedprox-mu", type=float, default=FEDPROX_MU)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--save-checkpoint", action="store_true")
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        help="保存 best checkpoint、逐样本预测、混淆矩阵与宏平均指标",
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--modality-dropout-p",
        type=float,
        default=None,
        help="训练期视频 Modality Dropout 概率（A0LMD/A1LMD/A1LIMD 默认 0.3）",
    )
    args = parser.parse_args()

    from md_train import is_md_variant, train_md_loop

    if is_md_variant(args.variant):
        helpers = {
            "load_samples": load_samples,
            "set_seed": set_seed,
            "collect_fusion_stats": collect_fusion_stats,
            "collect_spectral_params": collect_spectral_params,
            "collect_spectral_grads": collect_spectral_grads,
            "PROTOCOL_DEV": PROTOCOL_DEV,
            "PROTOCOL_FINAL": PROTOCOL_FINAL,
            "ALL_SUBJECTS": ALL_SUBJECTS,
            "NUM_CLASSES_MULTICLASS": NUM_CLASSES_MULTICLASS,
            "NUM_CLASSES_BINARY": NUM_CLASSES_BINARY,
            "TRAINER_VERSION": TRAINER_VERSION,
        }
        train_md_loop(args, helpers)
    else:
        train_loop(args)


if __name__ == "__main__":
    main()
