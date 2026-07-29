"""Deterministic classification metrics for fall-detection experiments.

Percentage-valued metrics are returned on a 0--100 scale. AUROC, AUPRC and
MCC are dimensionless and remain on their conventional 0--1 / -1--1 scales.
The implementation intentionally depends only on NumPy so that metric tests do
not depend on a particular scikit-learn binary build.
"""
from __future__ import annotations

import math

import numpy as np


def confusion_matrix_fixed(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        if not (0 <= int(truth) < num_classes and 0 <= int(pred) < num_classes):
            raise ValueError(f"label outside [0, {num_classes - 1}]: true={truth}, pred={pred}")
        cm[int(truth), int(pred)] += 1
    return cm


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Return one-based average ranks, including exact-score ties."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    return ranks


def binary_auroc(y_binary: np.ndarray, scores: np.ndarray) -> float | None:
    positives = y_binary == 1
    n_pos = int(positives.sum())
    n_neg = int(len(y_binary) - n_pos)
    if n_pos == 0 or n_neg == 0 or not np.isfinite(scores).all():
        return None
    ranks = _average_ranks(scores)
    rank_sum_pos = float(ranks[positives].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def binary_average_precision(y_binary: np.ndarray, scores: np.ndarray) -> float | None:
    """Non-interpolated average precision with score ties grouped together."""
    n_pos = int((y_binary == 1).sum())
    if n_pos == 0 or not np.isfinite(scores).all():
        return None
    order = np.argsort(-scores, kind="mergesort")
    labels = y_binary[order]
    ordered_scores = scores[order]
    tp = 0
    fp = 0
    previous_recall = 0.0
    average_precision = 0.0
    start = 0
    while start < len(labels):
        end = start + 1
        while end < len(labels) and ordered_scores[end] == ordered_scores[start]:
            end += 1
        group = labels[start:end]
        tp += int((group == 1).sum())
        fp += int((group == 0).sum())
        recall = tp / n_pos
        precision = _safe_div(tp, tp + fp)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return float(average_precision)


def _probability_for_positive(y_prob: np.ndarray | None, positive_label: int) -> np.ndarray | None:
    if y_prob is None:
        return None
    prob = np.asarray(y_prob, dtype=float)
    if prob.ndim == 2:
        if positive_label >= prob.shape[1]:
            raise ValueError("positive_label is outside probability columns")
        return prob[:, positive_label]
    if prob.ndim == 1:
        return prob
    raise ValueError("y_prob must be one- or two-dimensional")


def compute_classification_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    y_prob: np.ndarray | None = None,
    *,
    num_classes: int,
    positive_label: int = 1,
) -> dict:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    if yt.ndim != 1 or yp.ndim != 1 or len(yt) != len(yp):
        raise ValueError("y_true and y_pred must be one-dimensional arrays with equal length")

    cm = confusion_matrix_fixed(yt, yp, num_classes)
    support = cm.sum(axis=1).astype(float)
    predicted = cm.sum(axis=0).astype(float)
    true_positive = np.diag(cm).astype(float)
    precision = np.divide(true_positive, predicted, out=np.zeros_like(true_positive), where=predicted != 0)
    recall = np.divide(true_positive, support, out=np.zeros_like(true_positive), where=support != 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    total = int(cm.sum())
    out = {
        "accuracy": 100.0 * _safe_div(float(true_positive.sum()), total),
        "macro_precision": 100.0 * float(precision.mean()),
        "macro_recall": 100.0 * float(recall.mean()),
        "macro_f1": 100.0 * float(f1.mean()),
        "confusion_matrix": cm.tolist(),
        "n": total,
    }

    if num_classes != 2:
        out.update({
            "fall_recall": None,
            "specificity": None,
            "ppv": None,
            "npv": None,
            "fall_f1": None,
            "fnr": None,
            "fpr": None,
            "balanced_accuracy": None,
            "mcc": None,
            "auroc": None,
            "auc": None,
            "auprc": None,
        })
        return out

    if positive_label not in (0, 1):
        raise ValueError("binary positive_label must be 0 or 1")
    negative_label = 1 - positive_label
    tp = float(cm[positive_label, positive_label])
    fn = float(cm[positive_label, negative_label])
    fp = float(cm[negative_label, positive_label])
    tn = float(cm[negative_label, negative_label])
    sensitivity = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    ppv = _safe_div(tp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    fall_f1 = _safe_div(2.0 * ppv * sensitivity, ppv + sensitivity)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = _safe_div(tp * tn - fp * fn, denominator)

    scores = _probability_for_positive(y_prob, positive_label)
    if scores is not None and len(scores) != len(yt):
        raise ValueError("y_prob length must match y_true")
    y_binary = (yt == positive_label).astype(int)
    auroc = binary_auroc(y_binary, scores) if scores is not None else None
    auprc = binary_average_precision(y_binary, scores) if scores is not None else None
    out.update({
        "fall_recall": 100.0 * sensitivity,
        "specificity": 100.0 * specificity,
        "ppv": 100.0 * ppv,
        "npv": 100.0 * npv,
        "fall_f1": 100.0 * fall_f1,
        "fnr": 100.0 * (1.0 - sensitivity),
        "fpr": 100.0 * (1.0 - specificity),
        "balanced_accuracy": 50.0 * (sensitivity + specificity),
        "mcc": mcc,
        "auroc": auroc,
        "auc": auroc,
        "auprc": auprc,
        "false_alarms_per_100_nonfall_events": 100.0 * _safe_div(fp, tn + fp),
        "missed_falls_per_100_fall_events": 100.0 * _safe_div(fn, tp + fn),
    })
    return out

