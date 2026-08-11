#!/usr/bin/env python3
"""Compute event-level fall metrics from saved binary probabilities."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

PHASE = Path(__file__).resolve().parents[1]


def evaluate(path: Path, threshold: float) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))
    y = np.asarray([int(row["true_label"]) for row in rows])
    p = np.asarray([float(row["probabilities"][1]) for row in rows])
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y)), "threshold": threshold,
        "accuracy": float((pred == y).mean()),
        "fall_recall": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "ppv": float(tp / max(tp + fp, 1)), "npv": float(tn / max(tn + fn, 1)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "auroc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "auprc": float(average_precision_score(y, p)) if len(np.unique(y)) == 2 else None,
        "false_alarms_per_100_nonfall": float(100 * fp / max(tn + fp, 1)),
        "missed_falls_per_100_falls": float(100 * fn / max(tp + fn, 1)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path, nargs="+")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=PHASE / "summaries" / "binary_metrics.json")
    args = parser.parse_args()
    output = {str(path): evaluate(path, args.threshold) for path in args.predictions}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
