"""Towards VLM 评价指标（扩展 Fall-F1 / Fall-Precision）。"""
from __future__ import annotations

import sys
from pathlib import Path

SPECTRAL_CODE = Path(__file__).resolve().parents[3] / "upfall_spectral_fl" / "code"
SPECTRAL_BASELINES = SPECTRAL_CODE / "baselines"
for p in (str(SPECTRAL_CODE), str(SPECTRAL_BASELINES)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.metrics import compute_metrics  # noqa: E402
from sklearn.metrics import f1_score, precision_score, recall_score  # noqa: E402
import numpy as np  # noqa: E402


def enrich_binary_metrics(metrics: dict, y_true: list[int], y_pred: list[int]) -> dict:
    """在二分类指标上补充 fall_precision / fall_f1（0-100 尺度）。"""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    pos = metrics.get("positive_label", 1)
    out = dict(metrics)
    if yt.size == 0:
        out["fall_precision"] = 0.0
        out["fall_f1"] = 0.0
        return out
    out["fall_precision"] = float(100.0 * precision_score(yt, yp, pos_label=pos, zero_division=0))
    out["fall_f1"] = float(100.0 * f1_score(yt, yp, pos_label=pos, zero_division=0))
    # fall_recall 已由 compute_metrics 提供
    out["fall_f1_01"] = out["fall_f1"] / 100.0
    out["fall_precision_01"] = out["fall_precision"] / 100.0
    out["fall_recall_01"] = out.get("fall_recall", 0.0) / 100.0
    return out


def evaluate_predictions(
    y_true: list[int],
    y_pred: list[int],
    task: str,
    y_prob: np.ndarray | None = None,
) -> dict:
    num_classes = 11 if task == "multiclass" else 2
    base = compute_metrics(y_true, y_pred, y_prob=y_prob, num_classes=num_classes)
    if task == "binary":
        return enrich_binary_metrics(base, y_true, y_pred)
    return base
