"""Fall=1 / 11 类活动 评价指标。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from baselines.common.task_config import label_meta_binary, label_meta_multiclass

POSITIVE_LABEL = 1
POSITIVE_CLASS = "fall"
LABEL_SCHEMA = "fall_positive_v2"


def label_meta_v2() -> dict:
    """兼容旧调用：二分类元数据。"""
    return label_meta_binary()


def _empty_metrics(num_classes: int, meta: dict | None = None) -> dict:
    base = meta or (label_meta_binary() if num_classes == 2 else label_meta_multiclass())
    return {
        **base,
        "accuracy": 0.0,
        "macro_precision": 0.0,
        "macro_recall": 0.0,
        "macro_f1": 0.0,
        "confusion_matrix": [[0] * num_classes for _ in range(num_classes)],
        "n": 0,
        "fall_recall": 0.0 if num_classes == 2 else None,
        "specificity": 0.0 if num_classes == 2 else None,
        "auc": None,
    }


def compute_metrics(
    y_true: list[int] | np.ndarray,
    y_pred: list[int] | np.ndarray,
    y_prob: np.ndarray | None = None,
    num_classes: int = 2,
    label_meta: dict | None = None,
) -> dict:
    """计算 Accuracy、Macro-F1；二分类额外报告 Fall Recall / Specificity / AUC。"""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    meta = label_meta or (label_meta_binary() if num_classes == 2 else label_meta_multiclass())
    if yt.size == 0:
        return _empty_metrics(num_classes, meta)

    labels = list(range(num_classes))
    cm = confusion_matrix(yt, yp, labels=labels)

    out = {
        **meta,
        "accuracy": float(100.0 * accuracy_score(yt, yp)),
        "macro_precision": float(100.0 * precision_score(yt, yp, average="macro", zero_division=0, labels=labels)),
        "macro_recall": float(100.0 * recall_score(yt, yp, average="macro", zero_division=0, labels=labels)),
        "macro_f1": float(100.0 * f1_score(yt, yp, average="macro", zero_division=0, labels=labels)),
        "confusion_matrix": cm.tolist(),
        "n": int(len(yt)),
    }

    if num_classes == 2:
        pos = meta.get("positive_label", POSITIVE_LABEL)
        fall_recall = recall_score(yt, yp, pos_label=pos, zero_division=0)
        specificity = recall_score(yt, yp, pos_label=1 - pos, zero_division=0)
        out["fall_recall"] = float(100.0 * fall_recall)
        out["specificity"] = float(100.0 * specificity)
        if y_prob is not None:
            prob = np.asarray(y_prob, dtype=float)
            if prob.ndim == 2 and prob.shape[1] >= 2:
                fall_prob = prob[:, pos]
            else:
                fall_prob = prob
            if len(np.unique(yt)) > 1 and np.isfinite(fall_prob).all():
                try:
                    out["auc"] = float(roc_auc_score(yt, fall_prob))
                except ValueError:
                    out["auc"] = None
            else:
                out["auc"] = None
        else:
            out["auc"] = None
    else:
        out["fall_recall"] = None
        out["specificity"] = None
        out["auc"] = None
    return out
