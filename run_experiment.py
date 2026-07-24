"""Run FL-FD experiments (binary/multiclass, multiple input modes, repeated runs)."""
import argparse
import csv
import json
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score

from config import (
    BINARY_ROUNDS,
    INPUT_MODES,
    LOG_DIR,
    MULTICLASS_ROUNDS,
    NUM_CLASSES_BINARY,
    NUM_CLASSES_MULTICLASS,
    OUTPUT_DIR,
    PROCESSED_DIR,
)
from fedavg import evaluate_model, train_federated
from model import MyDataset


def load_client_data(task, mode, processed_dir=None):
    processed_dir = Path(processed_dir or PROCESSED_DIR)
    processed_dir = Path(processed_dir)
    train_path = processed_dir / f"Train_data_{task}_{mode}.pkl"
    test_path = processed_dir / f"Test_data_{task}_{mode}.pkl"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing client data for {task}/{mode}. "
            f"Run data_processing.py and build_client_data.py first."
        )
    with open(train_path, "rb") as f:
        train_clients = pickle.load(f)
    with open(test_path, "rb") as f:
        test_dataset = pickle.load(f)
    return train_clients, test_dataset


def run_single_experiment(
    task,
    mode,
    seed,
    rounds,
    verbose=True,
    processed_dir=None,
    fl_mode="correct",
    norm_type="batchnorm",
    metric_average="macro",
):
    train_clients, test_dataset = load_client_data(task, mode, processed_dir)
    if task == "binary":
        num_classes = NUM_CLASSES_BINARY
    else:
        num_classes = NUM_CLASSES_MULTICLASS

    total_train = sum(len(ds) for ds in train_clients)
    if total_train == 0:
        raise RuntimeError(f"没有可用于 {task}/{mode} 的训练样本")

    model, train_best_acc = train_federated(
        train_clients,
        test_dataset,
        num_classes=num_classes,
        num_rounds=rounds,
        seed=seed,
        verbose=verbose,
        fl_mode=fl_mode,
        norm_type=norm_type,
    )
    y_true, y_pred = evaluate_model(model, test_dataset)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred) * 100.0,
        "precision": precision_score(y_true, y_pred, average=metric_average, zero_division=0) * 100.0,
        "recall": recall_score(y_true, y_pred, average=metric_average, zero_division=0) * 100.0,
        "f1": f1_score(y_true, y_pred, average=metric_average, zero_division=0) * 100.0,
        "train_best_acc": train_best_acc,
        "fl_mode": fl_mode,
        "norm_type": norm_type,
    }
    return metrics, y_true, y_pred


def summarize_runs(run_metrics):
    keys = ["accuracy", "precision", "recall", "f1"]
    summary = {}
    for key in keys:
        values = [m[key] for m in run_metrics]
        summary[key] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }
    return summary


def save_results(task, mode, run_metrics, summary, output_dir=OUTPUT_DIR, tag=""):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    suffix = f"_{tag}" if tag else ""
    base = output_dir / f"{task}_{mode}{suffix}_{stamp}"

    meta = {
        "task": task,
        "mode": mode,
        "tag": tag,
        "runs": run_metrics,
        "summary": summary,
    }
    if run_metrics:
        meta["fl_mode"] = run_metrics[0].get("fl_mode")
        meta["norm_type"] = run_metrics[0].get("norm_type")

    with open(base.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    csv_path = output_dir / "results.csv"
    write_header = not csv_path.exists()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(
                ["timestamp", "task", "mode", "run", "accuracy", "precision", "recall", "f1"]
            )
        for idx, metrics in enumerate(run_metrics, start=1):
            writer.writerow(
                [
                    stamp,
                    task,
                    mode,
                    idx,
                    f"{metrics['accuracy']:.4f}",
                    f"{metrics['precision']:.4f}",
                    f"{metrics['recall']:.4f}",
                    f"{metrics['f1']:.4f}",
                ]
            )
        writer.writerow(
            [
                stamp,
                task,
                mode,
                "mean",
                f"{summary['accuracy']['mean']:.4f}",
                f"{summary['precision']['mean']:.4f}",
                f"{summary['recall']['mean']:.4f}",
                f"{summary['f1']['mean']:.4f}",
            ]
        )
    return base.with_suffix(".json")


def main():
    parser = argparse.ArgumentParser(description="FL-FD experiment runner")
    parser.add_argument("--task", choices=["binary", "multiclass"], required=True)
    parser.add_argument("--mode", choices=INPUT_MODES, default="TS+C1")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--seed-base", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--processed-dir",
        default=str(PROCESSED_DIR),
        help="Directory with Train_data_*.pkl / Test_data_*.pkl",
    )
    parser.add_argument("--tag", default="", help="结果文件名后缀")
    parser.add_argument(
        "--fl-mode",
        choices=["correct", "official", "fedbn"],
        default="correct",
        help="correct=标准 FedAvg; official=官方共享模型行为; fedbn=不聚合 BN 统计量",
    )
    parser.add_argument(
        "--norm",
        choices=["batchnorm", "groupnorm"],
        default="batchnorm",
        help="归一化层类型",
    )
    parser.add_argument(
        "--metric-average",
        choices=["macro", "weighted"],
        default="macro",
        help="P/R/F1 平均方式；论文表用 weighted 时 recall 与 accuracy 一致",
    )
    args = parser.parse_args()

    rounds = args.rounds
    if rounds is None:
        rounds = BINARY_ROUNDS if args.task == "binary" else MULTICLASS_ROUNDS

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_metrics = []
    for run_idx in range(args.runs):
        seed = args.seed_base + run_idx
        if not args.quiet:
            print(f"\n=== {args.task}/{args.mode} run {run_idx + 1}/{args.runs} seed={seed} ===")
        metrics, y_true, y_pred = run_single_experiment(
            args.task,
            args.mode,
            seed=seed,
            rounds=rounds,
            verbose=not args.quiet,
            processed_dir=args.processed_dir,
            fl_mode=args.fl_mode,
            norm_type=args.norm,
            metric_average=args.metric_average,
        )
        run_metrics.append(metrics)
        if not args.quiet:
            print(
                f"Run {run_idx + 1}: acc={metrics['accuracy']:.4f} "
                f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}"
            )

    summary = summarize_runs(run_metrics)
    result_path = save_results(args.task, args.mode, run_metrics, summary, tag=args.tag)

    print("\n=== Summary (mean ± std) ===")
    for key in ["accuracy", "precision", "recall", "f1"]:
        mean = summary[key]["mean"]
        std = summary[key]["std"]
        print(f"{key}: {mean:.4f} ± {std:.4f}")
    print(f"Results saved to {result_path}")

    if args.runs == 1 and args.task == "multiclass" and not args.quiet:
        labels = sorted(set(y_true) | set(y_pred))
        target_names = [f"A{i + 1}" for i in labels]
        print("\nClassification report:")
        print(classification_report(y_true, y_pred, labels=labels, target_names=target_names, digits=4))


if __name__ == "__main__":
    main()
