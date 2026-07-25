"""Generate publication figures from recorded metrics; never invent missing values."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ANALYSIS = Path(__file__).resolve().parent
PHASE = ANALYSIS.parent
WORKSPACE = PHASE.parents[1]
TOOLS = WORKSPACE / "code" / "tools"
for path in (ANALYSIS, TOOLS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from activity_labels import ACTIVITY_NAMES_ZH  # noqa: E402
from summarize_results import (  # noqa: E402
    METHOD_NAMES,
    aggregate,
    collect_records,
    select_final_method,
)

COLORS = ("#2468B4", "#E27A24", "#238B68", "#7451B8", "#5C6675")


def configure_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 15,
        "axes.labelsize": 17,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 13,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_figure(fig: plt.Figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output / f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def summary_map(summary: list[dict]) -> dict[tuple[str, str], dict]:
    return {(r["method"], r["split"]): r for r in summary}


def metric_comparison(
    methods: list[str], labels: list[str], summary: list[dict], output: Path, stem: str,
) -> None:
    lookup = summary_map(summary)
    rows = [lookup.get((m, "dev")) for m in methods]
    if any(r is None or r["n_seeds"] < 3 for r in rows):
        return
    x = np.arange(len(methods))
    width = 0.34
    fig, ax = plt.subplots(figsize=(max(9.5, 2.3 * len(methods)), 6.2))
    acc = [r["accuracy_mean"] for r in rows]
    f1 = [r["macro_f1_mean"] for r in rows]
    acc_std = [r["accuracy_std"] for r in rows]
    f1_std = [r["macro_f1_std"] for r in rows]
    ax.bar(x - width / 2, acc, width, yerr=acc_std, capsize=5,
           label="准确率", color=COLORS[0], edgecolor="white", linewidth=0.8)
    ax.bar(x + width / 2, f1, width, yerr=f1_std, capsize=5,
           label="宏平均F1", color=COLORS[1], edgecolor="white", linewidth=0.8)
    low = min(min(acc), min(f1))
    ax.set_ylim(max(0.0, low - 3.0), 100.0)
    ax.set_ylabel("得分（%）")
    ax.set_xticks(x, labels)
    ax.grid(axis="y", alpha=0.22, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower right")
    save_figure(fig, output, stem)


def aggregate_confusion(records: list[dict], method: str, split: str) -> np.ndarray | None:
    matrices = [
        np.asarray(r["confusion_matrix"], dtype=float)
        for r in records
        if r["method"] == method and r["split"] == split and r.get("confusion_matrix")
    ]
    if len(matrices) != 3 or any(m.shape != (11, 11) for m in matrices):
        return None
    return np.sum(matrices, axis=0)


def plot_confusion(records: list[dict], method: str, output: Path) -> None:
    split = "final" if aggregate_confusion(records, method, "final") is not None else "dev"
    cm = aggregate_confusion(records, method, split)
    if cm is None:
        return
    row_sum = cm.sum(axis=1, keepdims=True)
    normalized = np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum > 0) * 100.0
    fig, ax = plt.subplots(figsize=(14.5, 12.5))
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=100, aspect="equal")
    for i in range(11):
        for j in range(11):
            value = normalized[i, j]
            color = "white" if value >= 55 else "#172333"
            ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=10.5, color=color)
    ax.set_xlabel("预测类别")
    ax.set_ylabel("真实类别")
    ax.set_xticks(range(11), ACTIVITY_NAMES_ZH, rotation=42, ha="right")
    ax.set_yticks(range(11), ACTIVITY_NAMES_ZH)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.025)
    cbar.set_label("类别内比例（%）")
    save_figure(fig, output, "最终方法混淆矩阵")


def per_class_f1(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    den = 2 * tp + fp + fn
    return np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den > 0) * 100.0


def plot_class_delta(records: list[dict], method: str, output: Path) -> None:
    current = aggregate_confusion(records, method, "dev")
    baseline = aggregate_confusion(records, "a1l", "dev")
    if current is None or baseline is None:
        return
    delta = per_class_f1(current) - per_class_f1(baseline)
    colors = [COLORS[2] if v >= 0 else "#C84C4C" for v in delta]
    fig, ax = plt.subplots(figsize=(14.5, 6.5))
    x = np.arange(11)
    ax.bar(x, delta, color=colors, width=0.72)
    ax.axhline(0, color="#303642", linewidth=1.0)
    ax.set_ylabel("相对时域门控的F1变化（百分点）")
    ax.set_xticks(x, ACTIVITY_NAMES_ZH, rotation=38, ha="right")
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, output, "逐类别F1变化")


def plot_convergence(records: list[dict], output: Path) -> None:
    methods = ("a1l", "a4pl", "a4ln", "a4l")
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    plotted = 0
    for color, method in zip(COLORS, methods):
        series = []
        for row in records:
            if row["method"] != method or row["split"] != "dev":
                continue
            values = [h.get("val_accuracy") for h in row.get("round_history", [])]
            if values and all(v is not None for v in values):
                series.append(np.asarray(values, dtype=float))
        if len(series) != 3:
            continue
        length = min(map(len, series))
        matrix = np.stack([s[:length] for s in series])
        mean = matrix.mean(axis=0)
        std = matrix.std(axis=0, ddof=1)
        rounds = np.arange(1, length + 1)
        ax.plot(rounds, mean, color=color, linewidth=2.2, label=METHOD_NAMES[method])
        ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.14, linewidth=0)
        plotted += 1
    if plotted < 2:
        plt.close(fig)
        return
    ax.set_xlabel("通信轮次")
    ax.set_ylabel("开发集准确率（%）")
    ax.grid(alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    save_figure(fig, output, "收敛曲线")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PHASE / "generated" / "figures")
    args = parser.parse_args()
    configure_style()
    records = collect_records()
    summary = aggregate(records)
    selection = select_final_method(summary)
    selected = selection["method"]

    metric_comparison(
        ["a1l", "a4pl", "a4ln", "a4l"],
        ["时域门控", "普通直接注入", "归一化直接注入", "受控频域残差"],
        summary, args.output_dir, "注入结构对比",
    )
    metric_comparison(
        ["a4plu", "a4plr", "a4pl"],
        ["未归一化\n实部与虚部", "归一化\n仅实部", "归一化\n实部与虚部"],
        summary, args.output_dir, "频域描述消融",
    )
    metric_comparison(
        ["imul", "videol", "a1l", selected],
        ["仅惯性", "仅视觉", "时域双模态", METHOD_NAMES[selected]],
        summary, args.output_dir, "模态贡献对比",
    )
    plot_convergence(records, args.output_dir)
    plot_confusion(records, selected, args.output_dir)
    plot_class_delta(records, selected, args.output_dir)
    (args.output_dir.parent / "figure_manifest.json").write_text(
        json.dumps({
            "selected_method": selected,
            "selected_method_name": METHOD_NAMES[selected],
            "figures_are_generated_only_from_recorded_metrics": True,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
