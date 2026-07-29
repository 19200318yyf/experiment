#!/usr/bin/env python3
"""Redraw the recorded three-seed confusion matrix with real class names."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from plot_confusion_matrix import render


def main() -> None:
    repo = Path(__file__).resolve().parents[5]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--extract",
        type=Path,
        default=repo / "papers/upfall_spectral_fl/experiments/corrected_cross_spectrum/analysis/extract.json",
    )
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=repo / "figures/multiclass_confusion_matrix_cn",
    )
    args = parser.parse_args()
    rows = json.loads(args.extract.read_text(encoding="utf-8"))
    selected = [
        row for row in rows
        if row.get("method") == "a4l"
        and row.get("task") == "multiclass"
        and row.get("profile") == "r50lin_qcvnorm_v2fp"
        and row.get("split") == "val"
        and int(row.get("seed", -1)) in (42, 43, 44)
    ]
    if len(selected) != 3:
        raise ValueError(f"expected three recorded A4L rows, found {len(selected)}")
    counts = sum((np.asarray(row["cm"], dtype=float) for row in selected), np.zeros((11, 11)))
    row_sums = counts.sum(axis=1, keepdims=True)
    normalized = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums != 0) * 100.0
    render(normalized, args.output_prefix)
    print(f"recorded confusion matrix -> {args.output_prefix}")


if __name__ == "__main__":
    main()

