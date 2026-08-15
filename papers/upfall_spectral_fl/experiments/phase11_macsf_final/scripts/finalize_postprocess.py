#!/usr/bin/env python3
"""P1–P8 postprocess from completed artifacts. Never fills missing runs."""
from __future__ import annotations

import csv
import json
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
P10 = REPO / "papers" / "upfall_spectral_fl" / "experiments" / "phase10_reviewer_revision" / "runs_adam_aligned"
OUT = PHASE / "summaries" / "final_pack"
FIG = PHASE / "figures"
for path in (CODE, CODE / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from activity_labels import ACTIVITY_NAMES_ZH  # noqa: E402

BINARY_KEYS = (
    "accuracy", "fall_f1", "fall_recall", "specificity", "ppv", "npv",
    "balanced_accuracy", "mcc", "auroc", "auprc",
    "false_alarms_per_100_nonfall_events", "missed_falls_per_100_fall_events",
)
PAPER_NAME = {
    "A4PL": "MACSF",
    "A4PLR": "仅实部交叉频谱",
    "A4PLU": "未归一化复交叉频谱",
    "A1L": "时域门控",
}


def mean_std(values: list[float]) -> tuple[float, float, int]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        raise ValueError("empty metric group")
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return statistics.mean(clean), std, len(clean)


def metrics_block(result: dict) -> dict:
    return result.get("test_metrics") or result.get("val_metrics") or {}


def load_phase11() -> list[dict]:
    rows = []
    for done_path in sorted((PHASE / "runs").glob("*/DONE.json")):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        if done.get("status") != "DONE":
            continue
        result = json.loads((done_path.parent / "result.json").read_text(encoding="utf-8"))
        config = json.loads((done_path.parent / "run_config.json").read_text(encoding="utf-8"))
        block = metrics_block(result)
        rows.append({
            "source": "phase11",
            "run_dir": str(done_path.parent),
            "job_id": done.get("job_id"),
            "stage": done.get("stage"),
            "variant": config.get("variant"),
            "task": config.get("task"),
            "seed": int(config["seed"]),
            "fold": int(done.get("fold", config.get("fold", -1) or -1)),
            "eval_split": config.get("eval_split"),
            "best_round": result.get("best_round"),
            "metrics": block,
            "history": result.get("round_history") or [],
            "communication": result.get("communication") or {},
            "config": config,
            "predictions": done_path.parent / f"{config['eval_split']}_predictions.json",
        })
    return rows


def load_a1l() -> list[dict]:
    rows = []
    for config_path in sorted(P10.glob("*/run_config.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("method") != "fedavg" or config.get("variant") != "A1L":
            continue
        if config.get("optimizer") != "adam" or float(config.get("learning_rate", -1)) != 0.001:
            continue
        result_path = config_path.parent / "result.json"
        if not result_path.exists():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        profile = str(config.get("run_profile", ""))
        if "participating" in profile:
            stage = "E1"
            fold = -1
        elif "heldout" in profile:
            stage = "E2"
            fold = int(profile.rsplit("_f", 1)[-1])
        else:
            continue
        rows.append({
            "source": "phase10_a1l",
            "run_dir": str(config_path.parent),
            "job_id": config_path.parent.name,
            "stage": stage,
            "variant": "A1L",
            "task": config.get("task"),
            "seed": int(config["seed"]),
            "fold": fold,
            "eval_split": config.get("eval_split"),
            "best_round": result.get("best_round"),
            "metrics": metrics_block(result),
            "history": result.get("round_history") or [],
            "communication": result.get("communication") or {},
            "config": config,
            "predictions": config_path.parent / f"{config['eval_split']}_predictions.json",
        })
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def p1_binary(phase11: list[dict]) -> None:
    rows = []
    for record in phase11:
        if record["task"] != "binary" or record["stage"] not in {"E1", "E2"}:
            continue
        item = {
            "stage": record["stage"],
            "job_id": record["job_id"],
            "seed": record["seed"],
            "fold": record["fold"],
            "eval_split": record["eval_split"],
        }
        for key in BINARY_KEYS:
            item[key] = record["metrics"].get(key)
        rows.append(item)
    write_csv(OUT / "p1_binary_run_level.csv", rows, ["stage", "job_id", "seed", "fold", "eval_split", *BINARY_KEYS])
    summary = []
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        for key in BINARY_KEYS:
            grouped[(row["stage"], key)].append(row[key])
    for (stage, key), values in sorted(grouped.items()):
        mean, std, n = mean_std(values)
        summary.append({"stage": stage, "metric": key, "n": n, "mean": mean, "std_ddof1": std})
    write_csv(OUT / "p1_binary_summary.csv", summary, ["stage", "metric", "n", "mean", "std_ddof1"])


def p2_confusion(phase11: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    font_path = os.environ.get("CJK_FONT_PATH")
    candidates = [
        Path(font_path) if font_path else None,
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    ]
    for candidate in candidates:
        if candidate and candidate.is_file():
            font_manager.fontManager.addfont(str(candidate))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(candidate)).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    def collect(fold: int | None) -> np.ndarray:
        matrix = np.zeros((11, 11), dtype=float)
        n = 0
        for record in phase11:
            if record["stage"] != "E2" or record["task"] != "multiclass":
                continue
            if fold is not None and record["fold"] != fold:
                continue
            if not record["predictions"].exists():
                raise FileNotFoundError(record["predictions"])
            for row in json.loads(record["predictions"].read_text(encoding="utf-8")):
                matrix[int(row["true_label"]), int(row["pred_label"])] += 1
            n += 1
        if n == 0:
            raise SystemExit("no E2 multiclass predictions for confusion matrix")
        return matrix

    def save(matrix: np.ndarray, stem: str, title: str) -> None:
        counts_path = OUT / f"{stem}_counts.json"
        counts_path.write_text(json.dumps(matrix.tolist(), indent=2), encoding="utf-8")
        row_sums = matrix.sum(axis=1, keepdims=True)
        normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0) * 100.0
        fig, ax = plt.subplots(figsize=(9.5, 8.2), dpi=220)
        image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(11), ACTIVITY_NAMES_ZH, rotation=40, ha="right")
        ax.set_yticks(range(11), ACTIVITY_NAMES_ZH)
        ax.set_xlabel("预测类别")
        ax.set_ylabel("真实类别")
        ax.set_title(title)
        for i in range(11):
            for j in range(11):
                ax.text(j, i, f"{normalized[i, j]:.0f}", ha="center", va="center", fontsize=8)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="行归一化（%）")
        fig.tight_layout()
        FIG.mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(FIG / f"{stem}.pdf", bbox_inches="tight")
        plt.close(fig)

    save(collect(None), "p2_e2_multiclass_confusion_all_folds", "E2 严格未见受试者 11 类（5 折合计）")
    save(collect(3), "p2_e2_multiclass_confusion_fold3", "E2 最弱折 fold3 11 类")


def e5_setting(job_id: str) -> str:
    name = str(job_id)
    for prefix in (
        "E5_segments1", "E5_segments2", "E5_segments8", "E5_fft16", "E5_fft32",
        "E5_hann", "E5_hamming", "E5_dropdc",
    ):
        if name.startswith(prefix):
            return prefix.replace("E5_", "")
    raise ValueError(f"unrecognized E5 job_id: {job_id}")


def p3_e5(phase11: list[dict]) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in phase11:
        if record["stage"] != "E5":
            continue
        grouped[e5_setting(record["job_id"])].append(record)
    rows = []
    for setting, records in sorted(grouped.items()):
        values = [float(item["metrics"]["macro_f1"]) for item in records]
        mean, std, n = mean_std(values)
        best = max(records, key=lambda item: item["metrics"]["macro_f1"])
        rows.append({
            "setting": setting,
            "n": n,
            "macro_f1_mean": mean,
            "macro_f1_std_ddof1": std,
            "best_macro_f1": best["metrics"]["macro_f1"],
            "best_job_id": best["job_id"],
            "note": "默认 MACSF 仍是 4 segments / rectangular / keep DC；本表不作最终方案选择",
        })
    write_csv(
        OUT / "p3_e5_by_setting.csv",
        rows,
        ["setting", "n", "macro_f1_mean", "macro_f1_std_ddof1", "best_macro_f1", "best_job_id", "note"],
    )


def p4_e6() -> None:
    rows = []
    for path in sorted((PHASE / "summaries" / "robustness").glob("*/robustness_metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        source = str(payload.get("source_run") or path.parent.name)
        stage = "E1" if "phase11_e1" in source or "_e1_" in source else "E2"
        task = payload["task"]
        seed = payload["seed"]
        conditions = payload["conditions"]
        if len(conditions) != 22:
            raise RuntimeError(f"{path} has {len(conditions)} conditions, expected 22")
        for name, block in conditions.items():
            metrics = block["metrics"]
            retention = block.get("retention") or {}
            primary = "accuracy" if task == "binary" else "macro_f1"
            rows.append({
                "stage": stage,
                "task": task,
                "seed": seed,
                "condition": name,
                "accuracy": metrics.get("accuracy"),
                "macro_f1": metrics.get("macro_f1"),
                "fall_recall": metrics.get("fall_recall"),
                "primary": metrics.get(primary),
                "accuracy_drop_points": retention.get("accuracy_drop_points"),
                "macro_f1_drop_points": retention.get("macro_f1_drop_points"),
                "accuracy_retention_percent": retention.get("accuracy_retention_percent"),
                "macro_f1_retention_percent": retention.get("macro_f1_retention_percent"),
                "source": source,
            })
    write_csv(
        OUT / "p4_e6_run_level.csv",
        rows,
        [
            "stage", "task", "seed", "condition", "accuracy", "macro_f1", "fall_recall", "primary",
            "accuracy_drop_points", "macro_f1_drop_points", "accuracy_retention_percent",
            "macro_f1_retention_percent", "source",
        ],
    )
    summary = []
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["stage"], row["task"], row["condition"])].append(row)
    for key, items in sorted(grouped.items()):
        stage, task, condition = key
        primary_key = "accuracy" if task == "binary" else "macro_f1"
        drop_key = "accuracy_drop_points" if task == "binary" else "macro_f1_drop_points"
        keep_key = "accuracy_retention_percent" if task == "binary" else "macro_f1_retention_percent"
        mean, std, n = mean_std([item[primary_key] for item in items])
        drop_mean, drop_std, _ = mean_std([item[drop_key] for item in items])
        keep_mean, keep_std, _ = mean_std([item[keep_key] for item in items])
        summary.append({
            "stage": stage, "task": task, "condition": condition, "n": n,
            "metric": primary_key, "mean": mean, "std_ddof1": std,
            "drop_points_mean": drop_mean, "drop_points_std": drop_std,
            "retention_percent_mean": keep_mean, "retention_percent_std": keep_std,
        })
    write_csv(
        OUT / "p4_e6_summary.csv",
        summary,
        [
            "stage", "task", "condition", "n", "metric", "mean", "std_ddof1",
            "drop_points_mean", "drop_points_std", "retention_percent_mean", "retention_percent_std",
        ],
    )


def history_scores(history: list[dict], task: str) -> list[float]:
    preferred = "val_macro_f1" if task == "multiclass" else "val_accuracy"
    fallback = "val_accuracy"
    ordered = sorted(history, key=lambda row: int(row["round"]))
    key = preferred if preferred in ordered[0] else fallback
    return [float(item[key]) for item in ordered]


def p5_curves(phase11: list[dict], a1l: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # E2 round_history was not saved (test-split runs skip per-round eval logging).
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=220)
    panels = (
        (0, "binary", "参与客户端 · 二分类（Accuracy）"),
        (1, "multiclass", "参与客户端 · 11 类（有 Macro-F1 则用之，否则 Accuracy）"),
    )
    series = (("A4PL", phase11, "#1f5aa6", "MACSF"), ("A1L", a1l, "#c44e52", "时域门控"))
    for col, task, title in panels:
        ax = axes[col]
        for variant, pool, color, label in series:
            curves = [
                history_scores(item["history"], task)
                for item in pool
                if item["stage"] == "E1" and item["task"] == task and item["variant"] == variant and item["history"]
            ]
            if not curves:
                continue
            length = min(len(curve) for curve in curves)
            array = np.asarray([curve[:length] for curve in curves], dtype=float)
            mean = array.mean(axis=0)
            std = array.std(axis=0, ddof=1) if array.shape[0] > 1 else np.zeros(length)
            xs = np.arange(1, length + 1)
            ax.plot(xs, mean, color=color, label=f"{label} (n={len(curves)})")
            ax.fill_between(xs, mean - std, mean + std, color=color, alpha=0.18)
        ax.set_title(title)
        ax.set_xlabel("通信轮次")
        ax.set_ylabel("开发验证指标")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "p5_convergence_macsf_vs_temporal_gate.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / "p5_convergence_macsf_vs_temporal_gate.pdf", bbox_inches="tight")
    plt.close(fig)
    (OUT / "p5_note.md").write_text(
        "E2 严格协议的 `round_history` 为空，因此收敛曲线只使用 E1 参与客户端逐轮验证指标。"
        "时域门控历史日志多数只有 `val_accuracy`，11 类曲线在缺失 Macro-F1 时回退到 Accuracy。\n",
        encoding="utf-8",
    )


def p7_mean_std_best(phase11: list[dict], a1l: list[dict]) -> None:
    records = phase11 + a1l
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for item in records:
        if item["stage"] not in {"E1", "E2", "E4", "E4S", "E5"}:
            continue
        key = item["metrics"].get("macro_f1") if item["task"] == "multiclass" else item["metrics"].get("accuracy")
        if key is None:
            continue
        setting = ""
        if item["stage"] == "E5":
            setting = e5_setting(item["job_id"])
        if item["stage"] == "E4":
            setting = "real_only" if item["variant"] == "A4PLR" else "unnormalized"
        groups[(item["stage"], item["variant"], item["task"], setting)].append(item)
    rows = []
    for (stage, variant, task, setting), items in sorted(groups.items()):
        metric_name = "macro_f1" if task == "multiclass" else "accuracy"
        values = [
            float(item["metrics"][metric_name])
            for item in items
        ]
        mean, std, n = mean_std(values)
        best = max(items, key=lambda item: float(item["metrics"][metric_name]))
        rows.append({
            "stage": stage,
            "method_paper": PAPER_NAME.get(variant, variant),
            "variant": variant,
            "task": task,
            "setting": setting,
            "n": n,
            "metric": metric_name,
            "mean": mean,
            "std_ddof1": std,
            "best": best["metrics"][metric_name],
            "best_job_id": best["job_id"],
        })
    write_csv(
        OUT / "p7_mean_std_best.csv",
        rows,
        ["stage", "method_paper", "variant", "task", "setting", "n", "metric", "mean", "std_ddof1", "best", "best_job_id"],
    )


def p8_complexity(phase11: list[dict]) -> None:
    script = Path(__file__).with_name("profile_complexity.py")
    import subprocess
    output = OUT / "p8_complexity_probe.json"
    subprocess.run(
        [sys.executable, str(script), "--variants", "A1L", "A4PL", "A4PLR", "--repeats", "200", "--device", "cpu", "--output", str(output)],
        check=True,
    )
    comm_rows = []
    for item in phase11:
        if item["stage"] not in {"E1", "E2"} or item["variant"] != "A4PL":
            continue
        comm = item["communication"]
        comm_rows.append({
            "stage": item["stage"],
            "task": item["task"],
            "job_id": item["job_id"],
            "upload_bytes": comm.get("upload_bytes"),
            "download_bytes": comm.get("download_bytes"),
            "total_bytes": comm.get("total_bytes"),
            "total_mib": None if comm.get("total_bytes") is None else comm["total_bytes"] / 2**20,
        })
    write_csv(
        OUT / "p8_communication.csv",
        comm_rows,
        ["stage", "task", "job_id", "upload_bytes", "download_bytes", "total_bytes", "total_mib"],
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    phase11 = load_phase11()
    a1l = load_a1l()
    if len(phase11) < 110:
        raise SystemExit(f"expected at least 110 Phase11 DONE runs, found {len(phase11)}")
    p1_binary(phase11)
    p2_confusion(phase11)
    p3_e5(phase11)
    p4_e6()
    p5_curves(phase11, a1l)
    p7_mean_std_best(phase11, a1l)
    p8_complexity(phase11)
    (OUT / "README.md").write_text(
        "# Phase11 最终后处理包（P1–P8）\n\n"
        "- P6 审计见仓库内 `P6_FAIRNESS_AUDIT.md`。\n"
        "- E4S 仅实部严格 25 次完成后，重新运行本脚本以刷新 P7。\n"
        "- 时域门控 E6 完成后，用 `summaries/robustness_a1l/` 再汇总对照表。\n",
        encoding="utf-8",
    )
    print(f"wrote P1-P8 artifacts to {OUT} and {FIG}")


if __name__ == "__main__":
    main()
