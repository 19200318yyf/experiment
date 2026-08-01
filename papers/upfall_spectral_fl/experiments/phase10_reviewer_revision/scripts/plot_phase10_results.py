#!/usr/bin/env python3
"""Generate publication figures from completed Phase 10 JSON artifacts."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


PHASE = Path(__file__).resolve().parents[1]
PREFERRED_CJK_NAMES = (
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Source Han Sans SC",
    "Microsoft YaHei",
    "SimHei",
    "WenQuanYi Zen Hei",
)
KNOWN_CJK_PATHS = (
    Path("C:/Windows/Fonts/msyh.ttc"),
    Path("C:/Windows/Fonts/simhei.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
)


def resolve_cjk_font_path() -> Path:
    explicit = os.environ.get("CJK_FONT_PATH")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"CJK_FONT_PATH does not point to a font file: {path}")
        return path
    for path in KNOWN_CJK_PATHS:
        if path.is_file():
            return path

    from matplotlib import font_manager

    for entry in font_manager.fontManager.ttflist:
        if entry.name in PREFERRED_CJK_NAMES and Path(entry.fname).is_file():
            return Path(entry.fname)
    raise FileNotFoundError(
        "No Chinese font was found. Install fonts-noto-cjk or set CJK_FONT_PATH "
        "to a valid Noto Sans CJK/Source Han Sans font file."
    )


def configure_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    path = resolve_cjk_font_path()
    font_manager.fontManager.addfont(str(path))
    family = font_manager.FontProperties(fname=str(path)).get_name()
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family],
        "axes.unicode_minus": False,
        "font.size": 12,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    print(f"Chinese font: {family} ({path})")
    return plt


def save(plt, figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    figure.savefig(path.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def group_lookup(summary: dict) -> dict[tuple[str, str, str, str], dict]:
    return {
        (row["experiment"], row["method"], row["variant"], row["task"]): row
        for row in summary["groups"]
    }


METHOD_LABELS = {
    ("centralized", "A4L"): "集中式训练",
    ("local_only", "A4L"): "仅本地训练",
    ("fedavg", "A1L"): "联邦平均（时域）",
    ("fedprox", "A1L"): "近端联邦优化",
    ("scaffold", "A1L"): "控制变量联邦优化",
    ("fedper", "A1L"): "个性化联邦学习",
    ("fedavg", "A4L"): "所提方法",
    ("tinycfl_adapted", "full"): "跨模态轻量联邦方法",
    ("flfd_adapted", "TS+C1"): "联邦多模态跌倒检测方法",
}


def plot_strict(plt, lookup: dict, output: Path) -> None:
    methods = (
        ("centralized", "A4L"),
        ("fedavg", "A1L"),
        ("fedprox", "A1L"),
        ("scaffold", "A1L"),
        ("fedavg", "A4L"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), constrained_layout=True)
    colors = ("#4C78A8", "#72B7B2", "#F2CF5B", "#B279A2", "#E45756")
    for axis, task, metric, ylabel in (
        (axes[0], "binary", "accuracy", "准确率（%）"),
        (axes[1], "multiclass", "macro_f1", "宏平均 F1（%）"),
    ):
        rows = [lookup[("strict_heldout", method, variant, task)] for method, variant in methods]
        means = [row[f"{metric}_mean"] for row in rows]
        stds = [row[f"{metric}_std"] for row in rows]
        x = np.arange(len(methods))
        axis.bar(x, means, yerr=stds, color=colors, edgecolor="#30445C", linewidth=0.7, capsize=3)
        axis.set_xticks(x, [METHOD_LABELS[item] for item in methods], rotation=16, ha="right")
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", alpha=0.22, linewidth=0.7)
    save(plt, figure, output / "严格未见受试者结果")


def plot_sensitivity(plt, lookup: dict, output: Path) -> None:
    baseline = lookup[("participating", "fedavg", "A4L", "multiclass")]

    def point(variant: str | None, metric: str) -> tuple[float, float]:
        row = baseline if variant is None else lookup[("spectral_sensitivity", "fedavg", variant, "multiclass")]
        return row[f"{metric}_mean"], row[f"{metric}_std"]

    panels = (
        ("片段数", ["1", "2", "4", "8"], ["segments1", "segments2", None, "segments8"]),
        ("FFT 长度", ["8", "16", "32"], [None, "fft16", "fft32"]),
        ("窗函数", ["矩形窗", "汉宁窗", "汉明窗"], [None, "hann", "hamming"]),
        ("直流分量", ["保留", "移除"], [None, "dropdc"]),
    )
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), constrained_layout=True)
    for axis, (xlabel, labels, variants) in zip(axes.flat, panels):
        x = np.arange(len(labels))
        for metric, label, color, marker in (
            ("accuracy", "准确率", "#276FBF", "o"),
            ("macro_f1", "宏平均 F1", "#D95F02", "s"),
        ):
            values = [point(variant, metric)[0] for variant in variants]
            errors = [point(variant, metric)[1] for variant in variants]
            axis.errorbar(x, values, yerr=errors, color=color, marker=marker, linewidth=1.8, capsize=3, label=label)
        axis.set_xticks(x, labels)
        axis.set_xlabel(xlabel)
        axis.set_ylabel("指标值（%）")
        axis.grid(alpha=0.22, linewidth=0.7)
    axes[0, 0].legend(frameon=False, ncol=2)
    save(plt, figure, output / "频域参数敏感性")


def load_robustness(root: Path, task: str) -> list[dict]:
    payloads = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((root / task).glob("seed_*/robustness_metrics.json"))
    ]
    if len(payloads) != 5:
        raise FileNotFoundError(f"{task}: expected five robustness files, found {len(payloads)}")
    return payloads


def condition_values(payloads: list[dict], names: list[str], metric: str) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray([
        [float(payload["conditions"][name]["metrics"][metric]) for name in names]
        for payload in payloads
    ])
    return values.mean(axis=0), values.std(axis=0, ddof=1)


def plot_robustness(plt, root: Path, output: Path, task: str) -> None:
    payloads = load_robustness(root, task)
    metric = "fall_recall" if task == "binary" else "macro_f1"
    ylabel = "跌倒召回率（%）" if task == "binary" else "宏平均 F1（%）"
    figure, axes = plt.subplots(1, 3, figsize=(14.6, 4.5), constrained_layout=True)
    for modality, label, color in (("imu", "惯性模态", "#276FBF"), ("video", "视觉模态", "#D95F02")):
        names = ["clean"] + [f"{modality}_missing_{rate}" for rate in (25, 50, 75, 100)]
        mean, std = condition_values(payloads, names, metric)
        axes[0].errorbar([0, 25, 50, 75, 100], mean, yerr=std, marker="o", capsize=3, label=label, color=color)
    axes[0].set_xlabel("模态缺失比例（%）")
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False)

    for modality, label, color in (("imu", "惯性模态", "#276FBF"), ("video", "视觉模态", "#D95F02")):
        names = [f"{modality}_noise_{snr}db" for snr in (20, 10, 5)]
        mean, std = condition_values(payloads, names, metric)
        axes[1].errorbar([20, 10, 5], mean, yerr=std, marker="o", capsize=3, label=label, color=color)
    axes[1].invert_xaxis()
    axes[1].set_xlabel("信噪比（dB）")
    axes[1].set_ylabel(ylabel)

    offsets = (-8, -4, -2, 0, 2, 4, 8)
    names = ["clean" if offset == 0 else f"time_shift_{offset:+d}" for offset in offsets]
    mean, std = condition_values(payloads, names, metric)
    axes[2].errorbar(offsets, mean, yerr=std, marker="o", capsize=3, color="#7A5195")
    axes[2].axvline(0, color="#667085", linewidth=0.8, linestyle="--")
    axes[2].set_xlabel("视觉相对时间偏移（步）")
    axes[2].set_ylabel(ylabel)
    for axis in axes:
        axis.grid(alpha=0.22, linewidth=0.7)
    save(plt, figure, output / f"鲁棒性_{task}")


def plot_convergence(plt, run_roots: list[Path], output: Path) -> None:
    candidates: dict[tuple[str, str, int], tuple[int, list[float]]] = {}
    has_aligned = False
    configs: list[tuple[Path, dict]] = []
    for runs in run_roots:
        for config_path in runs.glob("*/run_config.json"):
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            configs.append((config_path, config))
            has_aligned = has_aligned or config.get("run_profile") == "phase10_adam_aligned_participating_v1"

    for config_path, config in configs:
        profile = config.get("run_profile")
        if config.get("task") != "multiclass":
            continue
        if has_aligned:
            accepted = profile == "phase10_adam_aligned_participating_v1" or (
                profile == "phase10_participating_v1" and config.get("method") == "scaffold"
            )
        else:
            accepted = profile == "phase10_participating_v1"
        if not accepted:
            continue
        result_path = config_path.parent / "result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        curve = [float(item["val_accuracy"]) for item in result.get("round_history", []) if "val_accuracy" in item]
        if curve:
            key = (str(config["method"]), str(config.get("variant", "")), int(config["seed"]))
            modified = result_path.stat().st_mtime_ns
            if key not in candidates or modified > candidates[key][0]:
                candidates[key] = (modified, curve)

    selected = (("fedavg", "A1L"), ("fedprox", "A1L"), ("scaffold", "A1L"), ("fedavg", "A4L"))
    figure, axis = plt.subplots(figsize=(8.8, 5.4), constrained_layout=True)
    colors = ("#4C78A8", "#F2A541", "#59A14F", "#E45756")
    for key, color in zip(selected, colors):
        curves = [value[1] for candidate, value in candidates.items() if candidate[:2] == key]
        if len(curves) != 5:
            raise FileNotFoundError(f"expected five convergence histories for {key}, found {len(curves)}")
        if len({len(curve) for curve in curves}) != 1:
            raise ValueError(f"inconsistent convergence history lengths for {key}")
        values = np.asarray(curves)
        mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
        rounds = np.arange(1, len(mean) + 1)
        axis.plot(rounds, mean, color=color, linewidth=1.9, label=METHOD_LABELS[key])
        axis.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
    axis.set_xlabel("通信轮次")
    axis.set_ylabel("验证准确率（%）")
    axis.grid(alpha=0.22, linewidth=0.7)
    axis.legend(frameon=False, ncol=2)
    save(plt, figure, output / "多分类任务收敛曲线")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, action="append")
    parser.add_argument("--summary", type=Path, default=PHASE / "generated" / "summaries" / "summary.json")
    parser.add_argument("--robustness", type=Path, default=PHASE / "generated" / "robustness")
    parser.add_argument("--output-dir", type=Path, default=PHASE / "generated" / "figures")
    args = parser.parse_args()
    run_roots = args.runs or [PHASE / "runs"]
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    lookup = group_lookup(summary)
    plt = configure_matplotlib()
    plot_strict(plt, lookup, args.output_dir)
    plot_sensitivity(plt, lookup, args.output_dir)
    plot_robustness(plt, args.robustness, args.output_dir, "binary")
    plot_robustness(plt, args.robustness, args.output_dir, "multiclass")
    plot_convergence(plt, run_roots, args.output_dir)
    print(f"Phase 10 figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
