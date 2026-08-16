"""FL-FD 实验入口：dev 协议仅用 Val，Test 不评分类指标。"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
CODE_ROOT = CODE_DIR.parent
TOOLS_DIR = CODE_DIR.parent / "tools"
for p in (str(CODE_ROOT), str(CODE_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from revision.clinical_metrics import compute_classification_metrics

from paths import (
    DATA_DIR,
    EXPERIMENTS_DIR,
    LABEL_SCHEMA_V2,
    POSITIVE_LABEL_V2,
    PROTOCOL_DEV,
    PROTOCOL_DEV_V2,
    PROTOCOL_FINAL,
    PROTOCOL_FINAL_V2,
    WORKSPACE_ROOT,
)
from constants import (
    ALL_SUBJECTS,
    BATCH_SIZE,
    BINARY_ROUNDS,
    CLIENTS_PER_ROUND,
    FEDPROX_MU,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    MOMENTUM,
    MULTICLASS_ROUNDS,
    NUM_CLASSES_BINARY,
    NUM_CLASSES_MULTICLASS,
)
from model import ImageDataset, get_device
from trainer import evaluate, samples_to_client_loaders, set_seed, train_centralized, train_federated


def load_split_samples(protocol: str, split: str, input_mode: str, data_root: Path | None = None) -> list:
    root = Path(data_root) if data_root else DATA_DIR
    path = root / protocol / "flfd" / input_mode / f"{split}.pkl"
    if not path.exists():
        return []
    with open(path, "rb") as f:
        return pickle.load(f)


def resolve_protocol_name(protocol: str) -> str:
    mapping = {
        "dev": PROTOCOL_DEV,
        "final": PROTOCOL_FINAL,
        "dev_v2": PROTOCOL_DEV_V2,
        "final_v2": PROTOCOL_FINAL_V2,
    }
    if protocol not in mapping:
        raise ValueError(f"未知 protocol: {protocol}")
    return mapping[protocol]


def is_dev_protocol(protocol: str) -> bool:
    return protocol in ("dev", "dev_v2")


def compute_binary_metrics(y_true: list[int], y_pred: list[int], y_prob) -> dict:
    metrics = compute_classification_metrics(
        y_true,
        y_pred,
        np.asarray(y_prob),
        num_classes=2,
        positive_label=POSITIVE_LABEL_V2,
    )
    return {
        "task": "binary",
        "label_schema": LABEL_SCHEMA_V2,
        "positive_class": "fall",
        "positive_label": POSITIVE_LABEL_V2,
        "label_key": "binary_label",
        **metrics,
    }


def collect_predictions(model, loader, device):
    import torch

    y_true, y_pred, probs = [], [], []
    if loader is None:
        return y_true, y_pred, probs
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            prob = torch.softmax(logits, dim=1).cpu().numpy()
            pred = logits.argmax(dim=1).cpu().numpy().tolist()
            y_pred.extend(pred)
            y_true.extend(y.numpy().tolist())
            probs.extend(prob)
    return y_true, y_pred, probs


def client_accuracy(model, train_samples, val_samples, label_key, device, batch_size):
    from torch.utils.data import DataLoader
    per_client = {}
    for cid, subject in enumerate(ALL_SUBJECTS):
        samples = [s for s in val_samples if s["client_id"] == cid]
        if not samples:
            continue
        loader = DataLoader(ImageDataset(samples, label_key), batch_size=batch_size, shuffle=False)
        m = evaluate(model, loader, device)
        per_client[f"subject_{subject}"] = m["accuracy"]
    if per_client:
        vals = list(per_client.values())
        per_client["mean"] = float(np.mean(vals))
        per_client["std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        per_client["min"] = float(np.min(vals))
        per_client["max"] = float(np.max(vals))
    return per_client


def save_run(run_dir: Path, config: dict, result: dict):
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def compute_metrics(y_true, y_pred, average="macro"):
    del average
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=NUM_CLASSES_MULTICLASS)
    return {
        **metrics,
        "precision": metrics["macro_precision"],
        "recall": metrics["macro_recall"],
        "f1": metrics["macro_f1"],
    }


def run_experiment(args) -> dict:
    protocol = resolve_protocol_name(args.protocol)
    label_key = "multiclass_label" if args.task == "multiclass" else "binary_label"
    num_classes = NUM_CLASSES_MULTICLASS if args.task == "multiclass" else NUM_CLASSES_BINARY
    use_dev = is_dev_protocol(args.protocol)
    data_root = Path(args.data_root) if args.data_root else DATA_DIR

    train_samples = load_split_samples(protocol, "train", args.input_mode, data_root)
    val_samples = load_split_samples(protocol, "val", args.input_mode, data_root) if use_dev else []
    if use_dev and not val_samples:
        raise RuntimeError(f"dev 协议需要 val.pkl，当前 data_root={data_root}")

    set_seed(args.seed)
    device = get_device()
    client_loaders, val_loader = samples_to_client_loaders(
        train_samples, val_samples, label_key, args.batch_size, ALL_SUBJECTS
    )

    if args.rounds is not None:
        rounds = args.rounds
    elif args.task == "binary":
        rounds = BINARY_ROUNDS
    else:
        rounds = MULTICLASS_ROUNDS
    if args.algorithm == "centralized":
        model, best_val_score, best_round = train_centralized(
            client_loaders, val_loader, num_classes, rounds, args.local_epochs,
            args.lr, args.momentum, args.norm, device, verbose=not args.quiet,
        )
    else:
        model, best_val_score, best_round = train_federated(
            client_loaders, val_loader, num_classes, rounds, args.local_epochs,
            args.lr, args.momentum, args.clients_per_round, args.algorithm,
            args.norm, device, fedprox_mu=args.fedprox_mu, verbose=not args.quiet,
        )

    if use_dev:
        if best_round is None or int(best_round) <= 0:
            raise RuntimeError(f"启用验证选模后 best_round 必须 > 0，实际为 {best_round}")

    # dev：只报告 Val；final：报告 Test（若存在）
    eval_split = "val" if use_dev else "test"
    eval_samples = load_split_samples(protocol, eval_split, args.input_mode, data_root)
    from torch.utils.data import DataLoader
    eval_loader = DataLoader(ImageDataset(eval_samples, label_key), batch_size=args.batch_size, shuffle=False) if eval_samples else None
    eval_metrics = evaluate(model, eval_loader, device)

    y_true, y_pred, probs = collect_predictions(model, eval_loader, device)

    result = {
        "task": args.task,
        "adaptation": "unified_protocol_flfd_gasf",
        "gaf_method": "summation",
        "selection_metric": "accuracy" if num_classes == 2 else "macro_f1",
        "best_val_score": best_val_score if use_dev else None,
        "best_val_acc": best_val_score if use_dev else None,
        "best_round": best_round,
        "data_root": str(data_root),
        f"{eval_split}_metrics": eval_metrics,
        "client_val_acc": client_accuracy(
            model, train_samples, val_samples if use_dev else eval_samples, label_key, device, args.batch_size
        ) if eval_samples or val_samples else {},
        "trainer_version": "v2_correct_aggregation",
    }
    if y_true:
        if args.task == "binary":
            result["val_metrics"] = compute_binary_metrics(y_true, y_pred, np.array(probs))
            if args.protocol in ("dev", "final"):
                result["val_metrics"]["label_schema"] = "fall_positive_v1"
        else:
            result["classification"] = compute_metrics(y_true, y_pred, args.metric_average)

    config = vars(args).copy()
    config["workspace"] = str(WORKSPACE_ROOT)
    config["protocol_name"] = protocol
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_{args.phase}_{args.algorithm}_{args.input_mode}_{args.task}_s{args.seed}"
    run_dir = Path(args.output_dir or (EXPERIMENTS_DIR / args.phase / "runs" / tag))
    save_run(run_dir, config, result)
    if not args.quiet:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description="FL-FD 论文实验 runner")
    parser.add_argument("--phase", default="phase0_protocol")
    parser.add_argument("--protocol", choices=["dev", "final", "dev_v2", "final_v2"], default="dev")
    parser.add_argument("--task", choices=["multiclass", "binary"], default="multiclass")
    parser.add_argument("--input-mode", choices=["TS", "C1", "TS+C1"], default="TS+C1")
    parser.add_argument("--algorithm", choices=["centralized", "fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--norm", choices=["batchnorm", "groupnorm"], default="batchnorm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--momentum", type=float, default=MOMENTUM)
    parser.add_argument("--clients-per-round", type=int, default=CLIENTS_PER_ROUND)
    parser.add_argument("--fedprox-mu", type=float, default=FEDPROX_MU)
    parser.add_argument("--metric-average", choices=["macro", "weighted"], default="macro")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--data-root", default=None, help="FL-FD pkl 根目录，默认 papers/upfall_spectral_fl/data")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
