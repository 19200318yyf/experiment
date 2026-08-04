#!/usr/bin/env python3
"""Create Chinese publication figures for the supplemental evaluations."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


PHASE = Path(__file__).resolve().parents[1]

from plot_phase10_results import configure_matplotlib, save


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(row: dict, key: str) -> float:
    value = row.get(key, "")
    if value in ("", None):
        raise ValueError(f"missing {key} in supplemental summary")
    return float(value)


def plot_thresholds(plt, clinical_dir: Path, output_dir: Path) -> None:
    rows = [
        row for row in read_csv(clinical_dir / "threshold_sweep_summary.csv")
        if row["scope"] == "strict"
    ]
    rows.sort(key=lambda row: float(row["threshold"]))
    if not rows:
        raise ValueError("strict threshold summary is empty")
    x = np.asarray([number(row, "threshold") for row in rows])
    figure, axis = plt.subplots(figsize=(7.6, 4.6))
    series = (
        ("fall_recall", "跌倒敏感度", "#1F77B4", "o"),
        ("ppv", "阳性预测值", "#D95F02", "s"),
        ("specificity", "特异度", "#1B9E77", "^"),
    )
    for metric, label, color, marker in series:
        mean = np.asarray([number(row, f"{metric}_mean") for row in rows])
        std = np.asarray([number(row, f"{metric}_std") for row in rows])
        axis.plot(x, mean, color=color, marker=marker, linewidth=2.0, label=label)
        axis.fill_between(x, mean - std, mean + std, color=color, alpha=0.12, linewidth=0)
    axis.set_xlabel("跌倒概率阈值")
    axis.set_ylabel("指标值（%）")
    axis.set_xticks(x)
    axis.grid(axis="y", alpha=0.24, linewidth=0.8)
    axis.legend(frameon=False, ncol=3, loc="lower center")
    figure.tight_layout()
    save(plt, figure, output_dir / "跌倒检测阈值敏感性")


def plot_subjects(plt, clinical_dir: Path, output_dir: Path) -> None:
    rows = [
        row for row in read_csv(clinical_dir / "subject_metrics_summary.csv")
        if row["scope"] == "strict"
    ]
    rows.sort(key=lambda row: int(row["client_id"]))
    if not rows:
        raise ValueError("strict subject summary is empty")
    x = np.arange(len(rows), dtype=float)
    labels = [f"受试者{int(row['client_id'])}" for row in rows]
    figure, axis = plt.subplots(figsize=(10.2, 4.9))
    for offset, metric, label, color, marker in (
        (-0.10, "fall_f1", "跌倒类 F1", "#6A3D9A", "o"),
        (0.10, "fall_recall", "跌倒敏感度", "#1F78B4", "s"),
    ):
        mean = np.asarray([number(row, f"{metric}_mean") for row in rows])
        std = np.asarray([number(row, f"{metric}_std") for row in rows])
        axis.errorbar(
            x + offset,
            mean,
            yerr=std,
            fmt=marker,
            markersize=5.5,
            capsize=3,
            linewidth=1.2,
            color=color,
            label=label,
        )
    axis.set_ylabel("指标值（%）")
    axis.set_xticks(x, labels, rotation=38, ha="right")
    axis.grid(axis="y", alpha=0.24, linewidth=0.8)
    axis.legend(frameon=False, ncol=2)
    figure.tight_layout()
    save(plt, figure, output_dir / "严格未见受试者逐人跌倒检出表现")


def plot_robustness(plt, robustness_dir: Path, output_dir: Path) -> None:
    rows = [
        row for row in read_csv(robustness_dir / "robustness_summary.csv")
        if row["scope"] == "strict" and row["task"] == "multiclass"
    ]
    lookup = {row["condition"]: row for row in rows}
    if "clean" not in lookup:
        raise ValueError("strict multiclass clean robustness row is missing")
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 4.2))

    rates = (0, 25, 50, 75, 100)
    for modality, label, color, marker in (
        ("imu", "惯性模态缺失", "#1F78B4", "o"),
        ("video", "视频模态缺失", "#E66101", "s"),
    ):
        names = ["clean"] + [f"{modality}_missing_{rate}" for rate in rates[1:]]
        values = [number(lookup[name], "macro_f1_retention_percent_mean") for name in names]
        axes[0].plot(rates, values, marker=marker, linewidth=2.0, color=color, label=label)
    axes[0].set_xlabel("模态缺失比例（%）")
    axes[0].set_ylabel("Macro-F1 保持率（%）")
    axes[0].legend(frameon=False)

    snr_values = (20, 10, 5)
    snr_x = np.arange(len(snr_values))
    for modality, label, color, marker in (
        ("imu", "惯性模态噪声", "#1F78B4", "o"),
        ("video", "视频模态噪声", "#E66101", "s"),
    ):
        names = [f"{modality}_noise_{snr}db" for snr in snr_values]
        values = [number(lookup[name], "macro_f1_retention_percent_mean") for name in names]
        axes[1].plot(snr_x, values, marker=marker, linewidth=2.0, color=color, label=label)
    axes[1].set_xlabel("信噪比（dB）")
    axes[1].set_xticks(snr_x, [str(value) for value in snr_values])
    axes[1].legend(frameon=False)

    offsets = (-8, -4, -2, 0, 2, 4, 8)
    names = ["clean" if offset == 0 else f"time_shift_{offset:+d}" for offset in offsets]
    values = [number(lookup[name], "macro_f1_retention_percent_mean") for name in names]
    axes[2].plot(offsets, values, marker="o", linewidth=2.0, color="#6A3D9A")
    axes[2].axvline(0, color="#A0A0A0", linewidth=1.0, linestyle="--")
    axes[2].set_xlabel("视频相对惯性的时间偏移（步）")

    for axis in axes:
        axis.grid(axis="y", alpha=0.24, linewidth=0.8)
    figure.tight_layout(w_pad=2.0)
    save(plt, figure, output_dir / "严格未见受试者输入扰动鲁棒性")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--supplemental-root",
        type=Path,
        default=PHASE / "generated_adam_aligned" / "supplemental",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    output = args.output_dir or (args.supplemental_root / "figures")
    plt = configure_matplotlib()
    plot_thresholds(plt, args.supplemental_root / "clinical", output)
    plot_subjects(plt, args.supplemental_root / "clinical", output)
    plot_robustness(plt, args.supplemental_root / "strict_robustness_summary", output)
    print(f"supplemental figures written to {output}")


if __name__ == "__main__":
    main()
