"""Fall=1 / 11 类活动 评价指标。"""
from __future__ import annotations

import numpy as np

from baselines.common.task_config import label_meta_binary, label_meta_multiclass
from revision.clinical_metrics import compute_classification_metrics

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
    """计算统一分类指标；二分类额外报告跌倒检测应用指标。"""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    meta = label_meta or (label_meta_binary() if num_classes == 2 else label_meta_multiclass())
    metrics = compute_classification_metrics(
        yt,
        yp,
        y_prob,
        num_classes=num_classes,
        positive_label=int(meta.get("positive_label", POSITIVE_LABEL)),
    )
    return {**meta, **metrics}
