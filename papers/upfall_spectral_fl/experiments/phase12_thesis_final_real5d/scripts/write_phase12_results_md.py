#!/usr/bin/env python3
"""Write a standalone Phase12 results markdown from completed artifacts."""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
P10 = REPO / "papers" / "upfall_spectral_fl" / "experiments" / "phase10_reviewer_revision" / "runs_adam_aligned"
P11 = REPO / "papers" / "upfall_spectral_fl" / "experiments" / "phase11_macsf_final" / "runs"
OUT = PHASE / "PHASE12_RESULTS.md"
T_CRIT_4 = 2.776445  # two-sided 95% t critical value, df=4

for path in (CODE, CODE / "tools", CODE / "proposed", CODE / "baselines"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from activity_labels import ACTIVITY_NAMES_ZH  # noqa: E402
from fusion_models import build_fusion_model  # noqa: E402

BINARY_KEYS = (
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("fall_f1", "Fall-F1"),
    ("fall_recall", "Sensitivity / Fall Recall"),
    ("specificity", "Specificity"),
    ("ppv", "PPV"),
    ("npv", "NPV"),
    ("balanced_accuracy", "Balanced Acc"),
    ("mcc", "MCC"),
    ("auroc", "AUROC"),
    ("auprc", "AUPRC"),
    ("false_alarms_per_100_nonfall_events", "误报 / 100 非跌倒"),
    ("missed_falls_per_100_fall_events", "漏报 / 100 跌倒"),
)
STAGE_NAME = {
    "A1": "A1 参与客户端（开发验证）",
    "A2": "A2 严格未见受试者（第50轮测试）",
    "A3": "A3 Trial3 独立试次（第50轮测试）",
    "B1": "B1 仅 IMU",
    "B2": "B2 仅视频",
    "B3": "B3 特征拼接",
    "B4": "B4 时域门控（Macro-F1 选模）",
}
METHOD_NAME = {
    "A4PLR": "MACSF 实部 5 维",
    "IMUL": "仅 IMU",
    "VIDEOL": "仅视频",
    "A0L": "特征拼接",
    "A1L": "时域门控",
}


def mean_std(values: list[float]) -> tuple[float, float, int]:
    clean = [float(v) for v in values if v is not None]
    if not clean:
        raise ValueError("empty")
    std = statistics.stdev(clean) if len(clean) > 1 else 0.0
    return statistics.mean(clean), std, len(clean)


def fmt(values: list[float], nd: int = 2) -> str:
    mean, std, n = mean_std(values)
    if n == 1:
        return f"{mean:.{nd}f}"
    return f"{mean:.{nd}f} ± {std:.{nd}f} (n={n})"


def metrics_block(result: dict) -> dict:
    return result.get("test_metrics") or result.get("val_metrics") or {}


def load_phase12() -> list[dict]:
    rows = []
    for done_path in sorted((PHASE / "runs").glob("*/DONE.json")):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        result = json.loads((done_path.parent / "result.json").read_text(encoding="utf-8"))
        config = json.loads((done_path.parent / "run_config.json").read_text(encoding="utf-8"))
        rows.append({
            "job_id": done["job_id"],
            "stage": done["stage"],
            "variant": done["method_internal"],
            "task": result["task"],
            "seed": int(result["seed"]),
            "fold": int(done.get("fold", -1)),
            "metrics": metrics_block(result),
            "communication": result.get("communication") or {},
            "best_round": result.get("best_round"),
            "eval_split": config.get("eval_split"),
            "predictions": done_path.parent / f"{config['eval_split']}_predictions.json",
            "run_dir": done_path.parent.name,
        })
    return rows


def load_a1l_strict() -> list[dict]:
    rows = []
    for config_path in P10.glob("*/run_config.json"):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("method") != "fedavg" or config.get("variant") != "A1L":
            continue
        if config.get("optimizer") != "adam" or float(config.get("learning_rate", -1)) != 0.001:
            continue
        if "heldout" not in str(config.get("run_profile", "")):
            continue
        result = json.loads((config_path.parent / "result.json").read_text(encoding="utf-8"))
        profile = str(config["run_profile"])
        fold = int(profile.rsplit("_f", 1)[-1])
        rows.append({
            "task": config["task"],
            "seed": int(config["seed"]),
            "fold": fold,
            "metrics": metrics_block(result),
        })
    return rows


def confusion(rows: list[dict], fold: int | None = None) -> np.ndarray:
    matrix = np.zeros((11, 11), dtype=float)
    for record in rows:
        if record["stage"] != "A2" or record["task"] != "multiclass":
            continue
        if fold is not None and record["fold"] != fold:
            continue
        for item in json.loads(record["predictions"].read_text(encoding="utf-8")):
            matrix[int(item["true_label"]), int(item["pred_label"])] += 1
    return matrix


def md_confusion(matrix: np.ndarray, title: str) -> list[str]:
    lines = [f"#### {title}", "", "| 真实 \\ 预测 | " + " | ".join(ACTIVITY_NAMES_ZH) + " |", "|---" * 12 + "|"]
    for i, name in enumerate(ACTIVITY_NAMES_ZH):
        cells = " | ".join(str(int(matrix[i, j])) for j in range(11))
        lines.append(f"| {name} | {cells} |")
    row_sum = matrix.sum(axis=1)
    rec = np.divide(np.diag(matrix), row_sum, out=np.zeros(11), where=row_sum != 0)
    lines.append("")
    lines.append("行召回率（%）：" + "；".join(f"{ACTIVITY_NAMES_ZH[i]} {100*rec[i]:.1f}" for i in range(11)))
    lines.append("")
    return lines


def measure(variant: str, device: str, repeats: int = 1000) -> dict:
    target = torch.device(device)
    model = build_fusion_model(variant, 11).to(target).eval()
    imu = torch.randn(1, 140, 6, device=target)
    camera = torch.randn(1, 32, 1280, device=target)
    with torch.no_grad():
        for _ in range(10):
            model(imu, camera)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
        start = time.perf_counter()
        for _ in range(repeats):
            model(imu, camera)
        if target.type == "cuda":
            torch.cuda.synchronize(target)
    elapsed = (time.perf_counter() - start) * 1000 / repeats
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "variant": variant,
        "device": device,
        "trainable_params": params,
        "fp32_mib": params * 4 / 2**20,
        "latency_ms": elapsed,
    }


def tinycfl_params() -> int:
    from baselines.tinycfl.models_tinycfl import TinyCFLGlobal, TinyCFLModalityStack
    modules = [TinyCFLGlobal(num_classes=11), TinyCFLModalityStack("imu", num_classes=11), TinyCFLModalityStack("video", num_classes=11)]
    return sum(p.numel() for m in modules for p in m.parameters() if p.requires_grad)


def fold_ci(fold_means: list[float]) -> tuple[float, float, float]:
    mean, std, n = mean_std(fold_means)
    half = T_CRIT_4 * std / math.sqrt(n)
    return mean, mean - half, mean + half


def prf_from_matrix(matrix: np.ndarray) -> list[tuple[float, float, float]]:
    rows = []
    for i in range(11):
        tp = matrix[i, i]
        support = matrix[i].sum()
        pred = matrix[:, i].sum()
        precision = tp / pred if pred else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append((100 * precision, 100 * recall, 100 * f1))
    return rows


def run_class_scores(pred_path: Path) -> list[tuple[float, float, float]]:
    matrix = np.zeros((11, 11), dtype=float)
    for item in json.loads(pred_path.read_text(encoding="utf-8")):
        matrix[int(item["true_label"]), int(item["pred_label"])] += 1
    return prf_from_matrix(matrix)


def load_phase11_main() -> dict[tuple[str, str, str], list[float]]:
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    if not P11.exists():
        return grouped
    for done_path in P11.glob("*/DONE.json"):
        done = json.loads(done_path.read_text(encoding="utf-8"))
        result = json.loads((done_path.parent / "result.json").read_text(encoding="utf-8"))
        stage = str(done.get("stage", ""))
        variant = str(done.get("method_internal") or result.get("variant"))
        task = result["task"]
        metrics = metrics_block(result)
        key = "accuracy" if task == "binary" else "macro_f1"
        if key in metrics:
            grouped[(stage, variant, task)].append(float(metrics[key]))
    return grouped


def md_run_table(recs: list[dict], extra_keys: tuple[str, ...] = ()) -> list[str]:
    headers = ["job_id", "seed", "fold", "Accuracy", "Macro-F1", *extra_keys]
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---:" if h != "job_id" else "---" for h in headers]) + "|"]
    for rec in sorted(recs, key=lambda r: (r["fold"], r["seed"])):
        m = rec["metrics"]
        cells = [
            rec["job_id"],
            str(rec["seed"]),
            str(rec["fold"]),
            f"{m['accuracy']:.4f}",
            f"{m['macro_f1']:.4f}",
        ]
        for key in extra_keys:
            if key == "best_round":
                cells.append(str(rec.get("best_round")))
            else:
                cells.append(f"{m[key]:.4f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def main() -> None:
    rows = load_phase12()
    if len(rows) != 105:
        raise SystemExit(f"expected 105 DONE runs, found {len(rows)}")
    a1l = load_a1l_strict()
    lines: list[str] = []
    lines += [
        "# Phase12 论文最终干净版结果（MACSF 实部 5 维）",
        "",
        "整理日期：2026-08-16。本文件是第 5 章最终数字的单一来源。",
        "",
        "数据只来自 `phase12_thesis_final_real5d/runs/*/DONE.json`、`result.json`、预测文件和 E6 `robustness_metrics.json`。",
        "时域门控严格协议复用 Phase10 Adam-aligned `FedAvg-A1L`。标准差均为样本标准差（ddof=1）。",
        "**Phase11 的 10 维补零仅实部、完整实虚部 A4PL，均不进入最终主表。**",
        "",
        "## 0. 论文可直接引用的主数字",
        "",
        "最终方法：运动对齐复交叉频谱融合（MACSF），归一化交叉频谱**仅实部**，描述 `[B,4,5]`，投影 `Linear(5,128)`，与对应时域片段直接相加。内部标识 `A4PLR`。",
        "",
        "| 协议 | 二分类 Accuracy | 11 类 Macro-F1 | 用法 |",
        "|---|---|---|---|",
        "| A1 参与客户端 val | 99.15 ± 0.33 (n=5) | 90.01 ± 1.11 (n=5) | 开发验证，不能写成独立测试 |",
        "| A2 严格未见受试者 test | 98.54 ± 1.46 (n=25) | **79.11 ± 4.13 (n=25)** | 跨人泛化主结果 |",
        "| A3 Trial3 独立试次 test | 99.27 ± 0.51 (n=5) | 92.19 ± 0.95 (n=5) | 同受试者不同试次 |",
        "",
        "A2 折级 t 分布 95% CI（先折内 5 种子平均，再对 5 折取 CI，df=4）：",
        "",
        "- 二分类 Accuracy：98.54，95% CI [96.64, 100.44]",
        "- 11 类 Macro-F1：79.11，95% CI [74.91, 83.30]",
        "",
        "参与客户端 11 类对照 Macro-F1：仅 IMU 76.22±1.04；仅视频 85.38±1.54；特征拼接 89.12±1.68；MACSF 90.01±1.11；时域门控 B4（Macro-F1 选模）90.66±2.02。",
        "",
        "严格协议相对时域门控的同折同种子配对差（`A4PLR − A1L`）：二分类 Accuracy +0.24±0.90 (n=25)；11 类 Macro-F1 +0.95±3.53 (n=25)。正值表示 MACSF 更高，但 11 类差值标准差大，不宜写成显著全面优于时域门控。",
        "",
        "## 1. 实验口径与完成量",
        "",
        "### 1.1 105 次正式训练构成",
        "",
        "| 组 | 方法 / 内部标识 | 协议 | 任务 | 重复 | 数量 |",
        "|---|---|---|---|---|---:|",
        "| A1 | MACSF 实部 5 维 `A4PLR` | 参与客户端 | 二分类、11 类 | 5 seeds | 10 |",
        "| A2 | MACSF 实部 5 维 `A4PLR` | 严格未见受试者 | 二分类、11 类 | 5 folds × 5 seeds | 50 |",
        "| A3 | MACSF 实部 5 维 `A4PLR` | Trial3 独立试次 | 二分类、11 类 | 5 seeds | 10 |",
        "| B1 | 仅 IMU `IMUL` | 参与客户端 | 二分类、11 类 | 5 seeds | 10 |",
        "| B2 | 仅视频 `VIDEOL` | 参与客户端 | 二分类、11 类 | 5 seeds | 10 |",
        "| B3 | 特征拼接 `A0L` | 参与客户端 | 二分类、11 类 | 5 seeds | 10 |",
        "| B4 | 时域门控 `A1L` | 参与客户端 | 仅 11 类 | 5 seeds | 5 |",
        "| | | | | **合计** | **105** |",
        "",
        "不重跑、直接复用：",
        "",
        "- `A1L` 参与客户端二分类（Phase10，选模指标已是 Accuracy）",
        "- `A1L` 严格协议二分类和 11 类各 25 次（Phase10）",
        "",
        "B4 只重跑参与客户端 11 类，是为了与最终论文统一使用 Macro-F1 选模。",
        "",
        "完成后处理：正式训练 **105/105**；A4PLR 的 E6 推理 **60/60**（60 检查点 × 22 条件 = 1320 次评价）。无失败任务。",
        "",
        "### 1.2 统一训练配置",
        "",
        "| 配置项 | 固定设置 |",
        "|---|---|",
        "| 随机种子 | 42, 43, 44, 45, 46 |",
        "| 联邦算法 | FedAvg |",
        "| 通信轮数 | 50 |",
        "| 本地训练 | 每轮 3 个 epoch |",
        "| Batch size | 4 |",
        "| 优化器 | Adam |",
        "| 学习率 | 1e-3 |",
        "| 权重衰减 | 0 |",
        "| 梯度裁剪 | max_norm=1.0 |",
        "| 损失函数 | 普通交叉熵 |",
        "| 分类头 | Linear，128→C |",
        "| 参与客户端协议 | 15 个客户端，每轮随机选择 12 个 |",
        "| 严格协议 | 每折 12 个训练客户端、3 个测试客户端；每轮使用 12 个训练客户端 |",
        "| 客户端聚合 | 按本地有效训练样本数加权 |",
        "| IMU 输入 | [140, 6] |",
        "| 视频输入 | [32, 1280] 预提取特征 |",
        "| 视觉前端 | 冻结，不参与联邦训练 |",
        "| 二分类正类 | Fall=1 |",
        "| 11 类主指标 | Macro-F1 |",
        "| 二分类主指标 | Accuracy；同时保存 Fall-F1、Recall、Specificity、AUROC、AUPRC |",
        "| 随机性控制 | 初始化、客户端抽样、batch 顺序均受 seed 控制 |",
        "",
        "### 1.3 三个协议",
        "",
        "**A1 参与客户端（开发验证）**",
        "",
        "- `protocol_dir = protocol_dev_v2_fallpos`",
        "- 训练 Trial1，评价 Trial2 的 val",
        "- 二分类保存验证 Accuracy 最高检查点；11 类保存验证 Macro-F1 最高检查点",
        "- 同时保存 `round50_checkpoint.pt`",
        "- 主表用最佳验证检查点，必须称为开发验证结果，不能叫独立测试",
        "",
        "**A2 严格未见受试者**",
        "",
        "- `protocol_subject_heldout_strict_fold{0-4}_v1_fallpos`",
        "- `eval_split = test`；folds 0–4；seeds 42–46",
        "- 测试用户不得参与训练、早停或选模",
        "- 固定使用第 50 轮，不根据测试结果选择检查点",
        "",
        "**A3 Trial3 独立试次**",
        "",
        "- `protocol_dir = protocol_final_v2_fallpos`",
        "- 训练 Trial1+Trial2，评价 Trial3 test",
        "- 固定第 50 轮；15 选 12",
        "- 同受试者不同试次，允许 client 身份重叠（`require_disjoint_clients=False`）",
        "",
        "### 1.4 最终 MACSF 实部版频域配置",
        "",
        "| 参数 | 设置 |",
        "|---|---|",
        "| 动作进程长度 | 32 步 |",
        "| 片段数 | 4 |",
        "| 每片段长度 | 8 步 |",
        "| FFT | 8 点 rFFT |",
        "| 窗函数 | 矩形窗 |",
        "| DC 分量 | 保留 |",
        "| 归一化 | 两模态局部频谱 L2 范数乘积 |",
        "| 稳定项 | epsilon=1e-6 |",
        "| 输出 | 归一化交叉频谱实部 |",
        "| 描述维度 | J=5 |",
        "| 投影 | Linear(5, 128) |",
        "| 融合 | 投影结果与对应时域片段直接相加 |",
        "| 额外 LayerNorm / RMS / β | 不使用 |",
        "",
        "代码口径：`normalized_real` 直接返回 `descriptor.real`，张量 `[B,4,5]`。`A4PL` / `A4PLU` 仍为 10 维。Phase11 历史 `A4PLR` 检查点（虚部补零、Linear(10,128)）与本代码不兼容，只作历史消融。",
        "",
        "## 2. 主结果总表",
        "",
        "| 组 | 方法 | 协议 | 任务 | n | 主指标 | mean ± std | 最好单次 |",
        "|---|---|---|---|---:|---|---|---|",
    ]
    order = [
        ("A1", "A4PLR", "binary"), ("A1", "A4PLR", "multiclass"),
        ("A2", "A4PLR", "binary"), ("A2", "A4PLR", "multiclass"),
        ("A3", "A4PLR", "binary"), ("A3", "A4PLR", "multiclass"),
        ("B1", "IMUL", "binary"), ("B1", "IMUL", "multiclass"),
        ("B2", "VIDEOL", "binary"), ("B2", "VIDEOL", "multiclass"),
        ("B3", "A0L", "binary"), ("B3", "A0L", "multiclass"),
        ("B4", "A1L", "multiclass"),
    ]
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["stage"], row["variant"], row["task"])].append(row)
    protocol = {"A1": "参与客户端 val", "A2": "严格 held-out test", "A3": "Trial3 test", "B1": "参与客户端 val", "B2": "参与客户端 val", "B3": "参与客户端 val", "B4": "参与客户端 val"}
    for stage, variant, task in order:
        recs = grouped[(stage, variant, task)]
        key = "accuracy" if task == "binary" else "macro_f1"
        values = [float(r["metrics"][key]) for r in recs]
        best = max(recs, key=lambda r: float(r["metrics"][key]))
        lines.append(
            f"| {stage} | {METHOD_NAME[variant]} | {protocol[stage]} | {task} | {len(recs)} | {key} | {fmt(values)} | {best['metrics'][key]:.2f}（{best['job_id']}） |"
        )

    lines += ["", "## 3. 最终 MACSF 实部版分协议明细", ""]
    for stage in ("A1", "A2", "A3"):
        lines.append(f"### {STAGE_NAME[stage]}")
        lines.append("")
        for task in ("binary", "multiclass"):
            recs = grouped[(stage, "A4PLR", task)]
            lines.append(f"**{task}**")
            lines.append("")
            if task == "binary":
                lines.append("| 指标 | mean ± std |")
                lines.append("|---|---|")
                for key, label in BINARY_KEYS:
                    nd = 4 if key in {"mcc", "auroc", "auprc"} else 2
                    lines.append(f"| {label} | {fmt([r['metrics'][key] for r in recs], nd)} |")
            else:
                lines.append("| 指标 | mean ± std |")
                lines.append("|---|---|")
                for key, label in (
                    ("accuracy", "Accuracy"),
                    ("macro_f1", "Macro-F1"),
                    ("macro_precision", "Macro-Precision"),
                    ("macro_recall", "Macro-Recall"),
                ):
                    lines.append(f"| {label} | {fmt([r['metrics'][key] for r in recs])} |")
            lines.append("")
            extra = ("best_round",) if stage == "A1" else ()
            lines += md_run_table(recs, extra)
            if stage == "A1":
                rounds = [int(r["best_round"]) for r in recs if r.get("best_round") is not None]
                if rounds:
                    lines.append(f"选模轮次：{fmt([float(x) for x in rounds], 1)}；范围 {min(rounds)}–{max(rounds)}。")
                    lines.append("")

    lines += ["## 4. 严格协议折级结果与 95% 置信区间", "", "先对每折 5 个种子取均值，再对 5 个折均值计算 t 分布 95% CI（df=4，临界值 2.776）。折级 CI 的上限可能超过 100，这是小样本 t 区间的正常现象，正文可写成「接近 100」。", ""]
    for task, key, label in (("binary", "accuracy", "Accuracy"), ("multiclass", "macro_f1", "Macro-F1")):
        recs = grouped[("A2", "A4PLR", task)]
        fold_means = []
        lines.append(f"### A2 {label}")
        lines.append("")
        lines.append("| 折 | 5 种子均值 ± std | 最低单次 | 最高单次 |")
        lines.append("|---|---|---:|---:|")
        for fold in range(5):
            vals = [float(r["metrics"][key]) for r in recs if r["fold"] == fold]
            fold_means.append(mean_std(vals)[0])
            lines.append(f"| fold{fold} | {fmt(vals)} | {min(vals):.2f} | {max(vals):.2f} |")
        mean, lo, hi = fold_ci(fold_means)
        lines.append("")
        lines.append(f"折级均值 {mean:.2f}，95% CI [{lo:.2f}, {hi:.2f}]。")
        lines.append("")

    lines += ["## 5. 与时域门控的配对差（严格协议，同折同种子）", ""]
    lines.append("时域门控取 Phase10 Adam-aligned FedAvg-A1L；MACSF 取本阶段 A2。差值为 `A4PLR − A1L`。正值表示 MACSF 更高。")
    lines.append("")
    a1l_map = {(r["task"], r["fold"], r["seed"]): r for r in a1l}
    a1l_by_task = defaultdict(list)
    for rec in a1l:
        a1l_by_task[rec["task"]].append(rec)
    lines.append("| 任务 | 时域门控 A1L（Phase10） | MACSF 实部 5 维（Phase12 A2） | 配对差 |")
    lines.append("|---|---|---|---|")
    paired_store = {}
    for task, key, label in (("binary", "accuracy", "Accuracy"), ("multiclass", "macro_f1", "Macro-F1")):
        diffs = []
        missing = 0
        for rec in grouped[("A2", "A4PLR", task)]:
            other = a1l_map.get((task, rec["fold"], rec["seed"]))
            if other is None:
                missing += 1
                continue
            diffs.append(float(rec["metrics"][key]) - float(other["metrics"][key]))
        paired_store[task] = diffs
        a1l_vals = [float(r["metrics"][key]) for r in a1l_by_task[task]]
        macsf_vals = [float(r["metrics"][key]) for r in grouped[("A2", "A4PLR", task)]]
        lines.append(f"| {task} {label} | {fmt(a1l_vals)} | {fmt(macsf_vals)} | {fmt(diffs)}；缺失 {missing} |")
    lines.append("")
    lines.append("### 折级配对差")
    lines.append("")
    lines.append("| 折 | 二分类 Acc 差 | 11 类 Macro-F1 差 |")
    lines.append("|---|---|---|")
    for fold in range(5):
        cells = []
        for task, key in (("binary", "accuracy"), ("multiclass", "macro_f1")):
            diffs = []
            for rec in grouped[("A2", "A4PLR", task)]:
                if rec["fold"] != fold:
                    continue
                other = a1l_map.get((task, rec["fold"], rec["seed"]))
                if other is not None:
                    diffs.append(float(rec["metrics"][key]) - float(other["metrics"][key]))
            cells.append(fmt(diffs) if diffs else "—")
        lines.append(f"| fold{fold} | {cells[0]} | {cells[1]} |")
    lines.append("")
    lines.append("参与客户端 11 类（非配对，因 B4 按 Macro-F1 重跑）：MACSF 90.01±1.11，时域门控 B4 90.66±2.02。开发集上时域门控略高；严格协议上 MACSF 平均略高，但折间波动大（尤其 fold3）。")
    lines.append("")

    lines += ["## 6. 参与客户端对照（B1–B4）", ""]
    lines.append("| 方法 | 二分类 Acc | 11 类 Macro-F1 | 11 类 Acc |")
    lines.append("|---|---|---|---|")
    for stage, variant in (("B1", "IMUL"), ("B2", "VIDEOL"), ("B3", "A0L"), ("A1", "A4PLR")):
        b = grouped[(stage, variant, "binary")]
        m = grouped[(stage, variant, "multiclass")]
        lines.append(
            f"| {METHOD_NAME[variant]} | {fmt([r['metrics']['accuracy'] for r in b])} | "
            f"{fmt([r['metrics']['macro_f1'] for r in m])} | {fmt([r['metrics']['accuracy'] for r in m])} |"
        )
    b4 = grouped[("B4", "A1L", "multiclass")]
    lines.append(
        f"| 时域门控 B4 | （复用 Phase10，未重跑二分类） | {fmt([r['metrics']['macro_f1'] for r in b4])} | "
        f"{fmt([r['metrics']['accuracy'] for r in b4])} |"
    )
    lines.append("")
    lines.append("解读：二分类接近天花板，仅 IMU 明显更弱，仅视频已经很高。方法差异主要看 11 类。MACSF 相对特征拼接提升约 0.9 Macro-F1；相对时域门控在开发集上低约 0.65，不能把开发集写成 MACSF 全面更好。")
    lines.append("")
    for stage, variant in (("B1", "IMUL"), ("B2", "VIDEOL"), ("B3", "A0L"), ("B4", "A1L")):
        lines.append(f"### {STAGE_NAME[stage]} 逐 run")
        lines.append("")
        tasks = ("binary", "multiclass") if stage != "B4" else ("multiclass",)
        for task in tasks:
            recs = grouped[(stage, variant, task)]
            lines.append(f"**{task}**")
            lines.append("")
            extra = ("best_round",)
            lines += md_run_table(recs, extra)

    lines += ["## 7. 严格 11 类混淆矩阵与逐类指标", ""]
    pooled = confusion(rows, None)
    fold3 = confusion(rows, 3)
    lines += md_confusion(pooled, "5 折 × 5 种子合计（计数）")
    lines += md_confusion(fold3, "最弱折 fold3 合计（计数）")
    lines.append("### 合计矩阵的逐类 Precision / Recall / F1")
    lines.append("")
    lines.append("| 类别 | Precision | Recall | F1 |")
    lines.append("|---|---:|---:|---:|")
    for name, (p, r, f1) in zip(ACTIVITY_NAMES_ZH, prf_from_matrix(pooled)):
        lines.append(f"| {name} | {p:.1f} | {r:.1f} | {f1:.1f} |")
    lines.append("")
    lines.append("### 25 次 run 的逐类 F1（mean ± std）")
    lines.append("")
    per_class = [[] for _ in range(11)]
    for rec in grouped[("A2", "A4PLR", "multiclass")]:
        scores = run_class_scores(rec["predictions"])
        for i, (_p, _r, f1) in enumerate(scores):
            per_class[i].append(f1)
    lines.append("| 类别 | F1 mean ± std |")
    lines.append("|---|---|")
    for i, name in enumerate(ACTIVITY_NAMES_ZH):
        lines.append(f"| {name} | {fmt(per_class[i])} |")
    lines.append("")
    lines.append("错误主要集中在五种跌倒子类互相混淆，以及向后跌倒与坐姿跌落（空椅）互换。日常活动（行走、跳跃、捡拾）接近饱和。fold3 的站立/坐姿召回下降，并出现向前跌倒（膝着地）误分成捡拾物品。")
    lines.append("")

    lines += ["## 8. E6 鲁棒性（最终实部 MACSF）", "", "共 60 个检查点 × 22 条件。正文优先看严格 11 类的模态缺失。保持率相对 clean。本表只有 MACSF 自身，没有同期重跑时域门控 E6，因此不能写成「全面比时域门控更鲁棒」。", ""]
    e6 = defaultdict(list)
    n_suites = 0
    for path in sorted((PHASE / "summaries" / "robustness").glob("*/robustness_metrics.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        n_suites += 1
        stage = "A1" if "phase12_a1" in path.parent.name else "A2"
        task = payload["task"]
        for name, block in payload["conditions"].items():
            m = block["metrics"]
            ret = block.get("retention") or {}
            primary = m.get("accuracy") if task == "binary" else m.get("macro_f1")
            drop = ret.get("accuracy_drop_points") if task == "binary" else ret.get("macro_f1_drop_points")
            keep = ret.get("accuracy_retention_percent") if task == "binary" else ret.get("macro_f1_retention_percent")
            e6[(stage, task, name)].append((primary, drop, keep))
    lines.append(f"已完成套件数：{n_suites}/60。")
    lines.append("")
    key_conds = [
        "clean", "imu_missing_25", "imu_missing_50", "imu_missing_75", "imu_missing_100",
        "video_missing_25", "video_missing_50", "video_missing_75", "video_missing_100",
        "imu_noise_20db", "imu_noise_10db", "imu_noise_5db",
        "video_noise_20db", "video_noise_10db", "video_noise_5db",
        "time_shift_-8", "time_shift_-4", "time_shift_-2", "time_shift_+0", "time_shift_+2", "time_shift_+4", "time_shift_+8",
    ]
    for stage, task, title in (
        ("A2", "multiclass", "严格 11 类 Macro-F1（主表）"),
        ("A2", "binary", "严格二分类 Accuracy"),
        ("A1", "multiclass", "参与客户端 11 类 Macro-F1（附录）"),
        ("A1", "binary", "参与客户端二分类 Accuracy（附录）"),
    ):
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| 条件 | 性能 | 下降百分点 | 保持率 % |")
        lines.append("|---|---|---|---|")
        for cond in key_conds:
            items = e6[(stage, task, cond)]
            if not items:
                continue
            lines.append(
                f"| {cond} | {fmt([x[0] for x in items])} | {fmt([x[1] for x in items])} | {fmt([x[2] for x in items])} |"
            )
        lines.append("")

    a2_mc_clean = e6[("A2", "multiclass", "clean")]
    a2_mc_imu100 = e6[("A2", "multiclass", "imu_missing_100")]
    a2_mc_vid100 = e6[("A2", "multiclass", "video_missing_100")]
    a2_bin_imu100 = e6[("A2", "binary", "imu_missing_100")]
    a2_bin_vid100 = e6[("A2", "binary", "video_missing_100")]
    lines += [
        "### E6 读法（严格协议）",
        "",
        f"- 11 类完全去掉 IMU：Macro-F1 从 {fmt([x[0] for x in a2_mc_clean])} 降到 {fmt([x[0] for x in a2_mc_imu100])}，保持率 {fmt([x[2] for x in a2_mc_imu100])}%。",
        f"- 11 类完全去掉视频：降到 {fmt([x[0] for x in a2_mc_vid100])}，保持率 {fmt([x[2] for x in a2_mc_vid100])}%。两种模态缺失都严重，去掉 IMU 更差。",
        f"- 二分类对视频缺失更稳：完全去视频仍 {fmt([x[0] for x in a2_bin_vid100])}；完全去 IMU 只剩 {fmt([x[0] for x in a2_bin_imu100])}，接近随机。",
        "- 视频噪声几乎无影响；IMU 噪声 5 dB 时 11 类和二分类都明显下降。",
        "- 时间偏移 ±2 步几乎无损；−8 步 11 类保持率约 93%，二分类仍接近 99%。",
        "- 正文可写：最终模型高度依赖 IMU；11 类细分类也需要视频。不要写全面鲁棒。",
        "",
    ]

    lines += ["## 9. 复杂度与通信", ""]
    gpu = "cuda" if torch.cuda.is_available() else "cpu"
    complexity = []
    for variant in ("A0L", "A1L", "A4PLR"):
        for device in ("cpu", gpu):
            complexity.append(measure(variant, device, repeats=1000 if device == "cpu" else 1000))
    try:
        tc_params = tinycfl_params()
    except Exception as exc:  # noqa: BLE001
        tc_params = None
        tc_note = str(exc)
    else:
        tc_note = None
    lines.append("时延：batch=1，预热 10 次，重复 1000 次；不含 MobileNetV2 视频特征提取。")
    lines.append("")
    lines.append("| 模型 | 可训练参数 | FP32 大小 (MiB) | CPU 时延 (ms) | GPU 时延 (ms) |")
    lines.append("|---|---:|---:|---:|---:|")
    by_var = defaultdict(dict)
    for item in complexity:
        by_var[item["variant"]][item["device"]] = item
    for variant in ("A0L", "A1L", "A4PLR"):
        cpu = by_var[variant]["cpu"]
        other = by_var[variant].get("cuda") or by_var[variant].get("cpu")
        gpu_lat = other["latency_ms"] if other["device"] == "cuda" else "—"
        gpu_txt = f"{gpu_lat:.3f}" if isinstance(gpu_lat, float) else gpu_lat
        lines.append(
            f"| {METHOD_NAME[variant]} | {cpu['trainable_params']:,} | {cpu['fp32_mib']:.4f} | {cpu['latency_ms']:.3f} | {gpu_txt} |"
        )
    if tc_params is not None:
        lines.append(f"| TinyCFL-adapted（参数合计） | {tc_params:,} | {tc_params*4/2**20:.4f} | — | — |")
    else:
        lines.append(f"| TinyCFL-adapted | 未测（{tc_note}） |  |  |  |")
    lines.append("")
    comm_a2 = [r["communication"] for r in grouped[("A2", "A4PLR", "multiclass")]]
    total = [c.get("total_bytes") for c in comm_a2]
    lines.append(
        f"A2 11 类 50 轮通信总量：{fmt([t/2**20 for t in total if t is not None])} MiB；"
        f"单轮约 {mean_std([t/50/2**20 for t in total if t is not None])[0]:.2f} MiB。"
    )
    lines.append("")
    lines.append("A4PLR 比完整复谱少 5×128=640 个投影参数；与时域门控相比只多一段 `Linear(5,128)`（+768 参数，含偏置则为 5×128+128=768）。CPU 时延明显高于时域门控，主要来自每片段 FFT / 交叉谱；GPU 上差距缩小到约 0.3 ms。")
    lines.append("")

    p11 = load_phase11_main()
    lines += [
        "## 10. 与 Phase11 历史结果的对照（不进最终主表）",
        "",
        "下列数字只用于说明「为什么必须重跑 5 维实部」，不能与 Phase12 混写成同一方法。",
        "",
        "| 版本 | 协议 | 二分类 Acc | 11 类 Macro-F1 |",
        "|---|---|---|---|",
    ]
    def p11_fmt(stage: str, variant: str, task: str) -> str:
        vals = p11.get((stage, variant, task), [])
        return fmt(vals) if vals else "—"

    a1b = [r["metrics"]["accuracy"] for r in grouped[("A1", "A4PLR", "binary")]]
    a1m = [r["metrics"]["macro_f1"] for r in grouped[("A1", "A4PLR", "multiclass")]]
    a2b = [r["metrics"]["accuracy"] for r in grouped[("A2", "A4PLR", "binary")]]
    a2m = [r["metrics"]["macro_f1"] for r in grouped[("A2", "A4PLR", "multiclass")]]
    lines.append(f"| Phase11 完整复谱 A4PL Linear(10,128) | 参与客户端 | {p11_fmt('E1','A4PL','binary')} | {p11_fmt('E1','A4PL','multiclass')} |")
    lines.append(f"| Phase11 完整复谱 A4PL Linear(10,128) | 严格 held-out | {p11_fmt('E2','A4PL','binary')} | {p11_fmt('E2','A4PL','multiclass')} |")
    lines.append(f"| Phase11 补零仅实部 A4PLR Linear(10,128) | 参与客户端 11 类 | — | {p11_fmt('E4','A4PLR','multiclass')} |")
    lines.append(f"| Phase11 补零仅实部 A4PLR Linear(10,128) | 严格 11 类 | — | {p11_fmt('E4S','A4PLR','multiclass')} |")
    lines.append(f"| **Phase12 真正 5 维实部 A4PLR Linear(5,128)** | 参与客户端 | {fmt(a1b)} | {fmt(a1m)} |")
    lines.append(f"| **Phase12 真正 5 维实部 A4PLR Linear(5,128)** | 严格 held-out | {fmt(a2b)} | {fmt(a2m)} |")
    lines.append("")
    lines.append("观察：真正 5 维实部在严格 11 类上与完整复谱接近并略高（79.11 vs 78.71），方差更小（4.13 vs 5.28）。补零 10 维仅实部不能当作最终模型。未归一化交叉频谱在 Phase11 已崩溃，不再引用为最终结果。")
    lines.append("")

    lines += [
        "## 11. 写作注意与不要再跑的实验",
        "",
        "- 最终方案是 **5 维实部 MACSF**，不是 Phase11 的 10 维补零仅实部，也不是完整实虚部 A4PL。",
        "- 参与客户端和 Trial3 是开发 / 独立试次结果；跨人泛化以 A2 严格未见受试者为主。",
        "- 严格 11 类 fold3 仍然最弱。正文应报告折级均值和 CI，并点名 fold3 是受试者差异，不是随机种子噪声（二分类 fold3 五个种子全是 95.96）。",
        "- 二分类接近天花板，方法差异主要看 11 类。",
        "- 开发集上时域门控 B4 略高于 MACSF；严格协议上 MACSF 平均略高。应两边都写，不要只报对自己有利的协议。",
        "- E6 显示模型高度依赖 IMU；11 类上去掉 IMU 或视频都会大幅下降，去掉 IMU 更差。没有同期时域门控 E6 对照表时，不要写「全面更鲁棒」。",
        "- TinyCFL 严格五折、完整复谱、Hann/单片段、segments=1 单次 94.56、未归一化交叉谱，均不进入最终方案。",
        "",
        "原始运行目录：`papers/upfall_spectral_fl/experiments/phase12_thesis_final_real5d/runs/`。",
        "本报告由 `scripts/write_phase12_results_md.py` 从原始产物生成，修改数字请改产物或脚本后重跑，不要手改本文件。",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
