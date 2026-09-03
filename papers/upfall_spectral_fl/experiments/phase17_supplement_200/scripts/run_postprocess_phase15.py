#!/usr/bin/env python3
"""Post-process Phase15 strict MACSF runs for E6/E7 (no training)."""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from common import PHASE, PHASE15, setup_import_paths

setup_import_paths()
from baselines.common.metrics import compute_metrics  # noqa: E402


def load_strict_runs() -> list[dict]:
    runs = []
    for done in sorted((PHASE15 / "runs").glob("*/DONE.json")):
        payload = json.loads(done.read_text(encoding="utf-8"))
        if payload.get("status") != "DONE":
            continue
        job_id = str(payload.get("job_id", ""))
        if not job_id.startswith("A2_") or "A4PLR" not in job_id:
            continue
        run_dir = done.parent
        result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
        metrics = result.get("test_metrics") or result.get("val_metrics") or {}
        runs.append({
            "job_id": job_id,
            "fold": int(payload.get("fold", -1)),
            "seed": int(payload.get("seed", -1)),
            "best_round": result.get("best_round"),
            "accuracy": float(metrics.get("accuracy", 0.0)),
            "macro_f1": float(metrics.get("macro_f1", 0.0)),
            "run_dir": str(run_dir),
        })
    return runs


def fold_stats(runs: list[dict]) -> dict:
    by_fold: dict[int, list[float]] = defaultdict(list)
    for row in runs:
        by_fold[row["fold"]].append(row["macro_f1"])
    summary = {}
    for fold in sorted(by_fold):
        vals = by_fold[fold]
        summary[str(fold)] = {
            "mean": statistics.mean(vals),
            "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }
    all_f1 = [row["macro_f1"] for row in runs]
    return {
        "per_fold": summary,
        "overall_macro_f1_mean": statistics.mean(all_f1),
        "overall_macro_f1_std": statistics.pstdev(all_f1) if len(all_f1) > 1 else 0.0,
        "n_runs": len(runs),
    }


def per_class_from_predictions(runs: list[dict]) -> dict:
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    per_run_f1: dict[int, list[float]] = defaultdict(list)
    for row in runs:
        pred_path = Path(row["run_dir"]) / "test_predictions.json"
        if not pred_path.exists():
            continue
        preds = json.loads(pred_path.read_text(encoding="utf-8"))
        y_true = [int(item["true_label"]) for item in preds]
        y_pred = [int(item["pred_label"]) for item in preds]
        y_true_all.extend(y_true)
        y_pred_all.extend(y_pred)
        metrics = compute_metrics(y_true, y_pred, num_classes=11)
        for class_index, f1 in enumerate(metrics.get("per_class_f1", [])):
            per_run_f1[class_index].append(float(f1))
    pooled = compute_metrics(y_true_all, y_pred_all, num_classes=11)
    per_class = []
    for class_index in range(11):
        vals = per_run_f1.get(class_index, [])
        per_class.append({
            "class_index": class_index,
            "precision": pooled.get("per_class_precision", [0.0] * 11)[class_index],
            "recall": pooled.get("per_class_recall", [0.0] * 11)[class_index],
            "f1_pooled": pooled.get("per_class_f1", [0.0] * 11)[class_index],
            "f1_run_mean": statistics.mean(vals) if vals else 0.0,
            "f1_run_std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        })
    return {
        "confusion_matrix": pooled.get("confusion_matrix"),
        "per_class": per_class,
        "n_runs_with_predictions": len(per_run_f1.get(0, [])),
    }


def main() -> None:
    runs = load_strict_runs()
    if len(runs) != 25:
        raise SystemExit(f"expected 25 strict A4PLR runs, found {len(runs)}")
    out_dir = PHASE / "analysis" / "postprocess_phase15"
    out_dir.mkdir(parents=True, exist_ok=True)
    e6 = fold_stats(runs)
    e7 = per_class_from_predictions(runs)
    (out_dir / "E6_strict_fold_variation.json").write_text(
        json.dumps(e6, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "E7_strict_per_class.json").write_text(
        json.dumps(e7, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"E6 overall Macro-F1: {e6['overall_macro_f1_mean']:.2f} ± {e6['overall_macro_f1_std']:.2f}")
    for fold, stats in e6["per_fold"].items():
        print(f"  fold{fold}: {stats['mean']:.2f} ± {stats['std']:.2f}")
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
