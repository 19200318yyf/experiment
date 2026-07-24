#!/usr/bin/env python3
"""打包论文实验章所需指标、result 与 A4L 实现说明。"""
from __future__ import annotations

import csv
import json
import re
import shutil
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parent
PAPER = ROOT.parents[1]
PHASE7 = PAPER / "experiments" / "phase7_unified"
PHASE8 = PAPER / "experiments" / "phase8_supplement"
CODE = PAPER / "code" / "proposed" / "fusion_models.py"

ACTIVITY_LABELS = [f"Act{i + 1}" for i in range(11)]


def _parse_seed(name: str) -> int | None:
    m = re.search(r"_s(\d+)", name)
    return int(m.group(1)) if m else None


def _primary_metrics(data: dict) -> dict:
    """取 val 或 test（final_v2 held-out）指标块。"""
    for key in ("val_metrics", "test_metrics", "val_metrics_modality_mean"):
        vm = data.get(key)
        if isinstance(vm, dict) and vm.get("accuracy") is not None:
            return vm, key
    return {}, ""


def _per_class_f1(cm: list[list[int]]) -> list[float]:
    arr = np.asarray(cm, dtype=int)
    n = arr.shape[0]
    f1s = []
    for c in range(n):
        tp = arr[c, c]
        fp = arr[:, c].sum() - tp
        fn = arr[c, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        f1s.append(100.0 * f1)
    return f1s


def _extract_run_row(run_dir: Path, phase: str) -> dict | None:
    rp = run_dir / "result.json"
    if not rp.exists():
        return None
    with open(rp, encoding="utf-8") as f:
        data = json.load(f)
    cfg = {}
    cfgp = run_dir / "run_config.json"
    if cfgp.exists():
        with open(cfgp, encoding="utf-8") as f:
            cfg = json.load(f)

    vm, metric_split = _primary_metrics(data)
    cm = vm.get("confusion_matrix") or []
    per_class = _per_class_f1(cm) if cm else []

    method = (data.get("method") or cfg.get("method") or "unknown").lower()
    task = data.get("task") or cfg.get("task") or "unknown"
    seed = cfg.get("seed") or _parse_seed(run_dir.name)

    row = {
        "phase": phase,
        "run_name": run_dir.name,
        "run_dir": str(run_dir),
        "method": method,
        "task": task,
        "seed": seed,
        "metric_split": metric_split,
        "best_round": data.get("best_round"),
        "best_val_acc": data.get("best_val_acc"),
        "accuracy": vm.get("accuracy"),
        "macro_precision": vm.get("macro_precision"),
        "macro_recall": vm.get("macro_recall"),
        "macro_f1": vm.get("macro_f1"),
        "fall_recall": vm.get("fall_recall"),
        "specificity": vm.get("specificity"),
        "auc": vm.get("auc"),
        "n_samples": vm.get("n"),
        "per_class_f1": per_class,
        "confusion_matrix": cm,
    }
    return row


def _collect_phase7_runs() -> list[dict]:
    rows = []
    for run_dir in sorted(PHASE7.glob("runs/**/")):
        if not (run_dir / "result.json").exists():
            continue
        if "r50lin_v2fp" not in run_dir.name:
            continue
        row = _extract_run_row(run_dir, "phase7")
        if row and row.get("accuracy") is not None:
            rows.append(row)
    return rows


def _find_runs(name_substr: str, base: Path) -> list[Path]:
    out = []
    for rp in base.glob("runs/**/result.json"):
        if name_substr in rp.parent.name:
            out.append(rp.parent)
    return sorted(out)


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = dict(r)
            if "per_class_f1" in out and isinstance(out["per_class_f1"], list):
                for i, v in enumerate(out["per_class_f1"]):
                    out[f"f1_{ACTIVITY_LABELS[i] if i < 11 else i}"] = round(v, 4)
                del out["per_class_f1"]
            if "confusion_matrix" in out:
                del out["confusion_matrix"]
            w.writerow(out)


def _slim_result(data: dict) -> dict:
    """去掉 round_history，保留论文写作所需字段。"""
    slim = {k: v for k, v in data.items() if k != "round_history"}
    slim["round_history_omitted"] = True
    slim["num_rounds"] = len(data.get("round_history") or [])
    return slim


def _enrich_phase7_summary(rows: list[dict]) -> dict:
    """在 phase7_upu_summary 基础上补二分类 Fall Recall / Specificity / AUC。"""
    src = PHASE7 / "summaries" / "phase7_upu_summary.json"
    with open(src, encoding="utf-8") as f:
        base = json.load(f)

    by_name = {r["run_name"]: r for r in rows}
    enriched_runs = []
    for item in base.get("runs", []):
        name = item.get("name") or Path(item.get("run_dir", "")).name
        extra = by_name.get(name, {})
        enriched_runs.append({
            **item,
            "best_round": extra.get("best_round"),
            "fall_recall": extra.get("fall_recall"),
            "specificity": extra.get("specificity"),
            "auc": extra.get("auc"),
            "macro_precision": extra.get("macro_precision"),
            "macro_recall": extra.get("macro_recall"),
            "metric_split": extra.get("metric_split"),
        })

    # 按 method|task 聚合
    groups: dict[str, list[dict]] = {}
    for r in enriched_runs:
        key = f"{r['method']}|{r['task']}"
        groups.setdefault(key, []).append(r)

    aggregates = {}
    for key, items in groups.items():
        method, task = key.split("|", 1)
        accs = [x["accuracy"] for x in items if x.get("accuracy") is not None]
        f1s = [x["macro_f1"] for x in items if x.get("macro_f1") is not None]
        agg = {
            "method": method,
            "task": task,
            "n_seeds": len(items),
            "accuracy_mean": st.mean(accs) if accs else None,
            "accuracy_std": st.pstdev(accs) if len(accs) > 1 else 0.0,
            "macro_f1_mean": st.mean(f1s) if f1s else None,
            "macro_f1_std": st.pstdev(f1s) if len(f1s) > 1 else 0.0,
            "per_seed": {str(x["seed"]): x for x in items},
        }
        if task == "binary":
            for metric in ("fall_recall", "specificity", "auc"):
                vals = [x.get(metric) for x in items if x.get(metric) is not None]
                agg[f"{metric}_mean"] = st.mean(vals) if vals else None
                agg[f"{metric}_std"] = st.pstdev(vals) if len(vals) > 1 else 0.0
        aggregates[key] = agg

    return {
        "source": str(src),
        "description": "Phase7 UPU 汇总，已补 best_round 与二分类 Fall Recall/Specificity/AUC",
        "runs": enriched_runs,
        "aggregates": aggregates,
    }


def _write_a4l_implementation_md(out: Path) -> None:
    text = CODE.read_text(encoding="utf-8")
    lines = text.splitlines()

    def grab(start_pat: str, end_line: int | None = None, max_lines: int = 80) -> str:
        start = next(i for i, ln in enumerate(lines) if start_pat in ln)
        end = start + max_lines if end_line is None else end_line
        chunk = lines[start:end]
        # 截到下一个顶格 class/def（同级）
        base_indent = len(chunk[0]) - len(chunk[0].lstrip())
        trimmed = [chunk[0]]
        for ln in chunk[1:]:
            if ln.strip() and not ln.startswith(" ") and not ln.startswith("\t") and ln.strip().startswith(("class ", "def ")):
                break
            trimmed.append(ln)
        return "\n".join(trimmed)

    sections = [
        ("q_cv 构造：运动能量与段内频域相干", "def build_motion_cross_descriptor", None),
        ("q_cv 底层：segment_frequency_coherence", "def segment_frequency_coherence", None),
        ("RMSAlign 与 β：MACSResidualGateCore（A4L 核心）", "class MACSResidualGateCore", None),
        ("A4L 前向：MotionAlignedCrossModalSpectralGateFusion", "class MotionAlignedCrossModalSpectralGateFusion", None),
        ("工厂：build_fusion_model 中 A4L 分支", 'if variant == "A4L":', None),
    ]

    md = [
        "# A4L（MACS-Gate v2）实现要点",
        "",
        "> 源文件：`code/proposed/fusion_models.py`",
        "",
        "## 论文公式对照摘要",
        "",
        "| 符号 | 代码实现 | 说明 |",
        "|------|----------|------|",
        "| **q_cv** | `build_motion_cross_descriptor` → `segment_frequency_coherence` | IMU/视频运动能量序列分段 rFFT，相干+相位差 → `[B,N,10]` |",
        "| **A1 基座** | `A1GateCore(primary=\"video\")` | `z_base = h_v + σ(W·[h_v,h_i,h_v⊙h_i,|h_v−h_i|]) · h_i` |",
        "| **RMSAlign** | `spectral * (base_rms / spec_rms)` | 将 `Proj(LN(q_cv.detach()))` 的 RMS 对齐到 A1 输出 RMS |",
        "| **β** | `raw_beta=0` 初始化，`β = 0.1·tanh(raw_beta)` | **零初始化、有界**（最大 0.1）；非硬 clip 参数 |",
        "| **输出** | `z = z_base + β · spectral_aligned` | 训练初期 ≈ A1L，频域残差渐进启用 |",
        "",
    ]

    for title, pat, _ in sections:
        try:
            code = grab(pat)
        except StopIteration:
            code = f"# 未找到: {pat}"
        md.extend([f"## {title}", "", "```python", code, "```", ""])

    out.write_text("\n".join(md), encoding="utf-8")


def _fmt(v, digits=2, suffix="%") -> str:
    if v is None or v == "":
        return "—"
    if isinstance(v, float):
        if suffix == "%":
            return f"{v:.{digits}f}{suffix}"
        return f"{v:.{digits}f}"
    return str(v)


def _cm_markdown(labels: list[str], cm: list[list[int]]) -> str:
    header = "| 真实 \\ 预测 | " + " | ".join(labels) + " |"
    sep = "|" + "---|" * (len(labels) + 1)
    rows = [header, sep]
    for i, row in enumerate(cm):
        rows.append("| **" + labels[i] + "** | " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(rows)


def _write_gpt_bundle(
    enriched: dict,
    phase7_rows: list[dict],
    focus_rows: list[dict],
    final_rows: list[dict],
    cm_pack: dict,
) -> None:
    """生成 GPT 可直接读取的 Markdown（纯文本，无 JSON 依赖）。"""
    gpt = ROOT / "gpt"
    gpt.mkdir(parents=True, exist_ok=True)

    # --- 01 主表 ---
    lines = [
        "# Phase7 UPU 主实验结果（论文主表）",
        "",
        "协议：dev_v2 · 50轮 · Linear头 · Val Acc选模 · seeds 42/43/44",
        "",
        "## 汇总（均值±标准差）",
        "",
        "| 方法 | 二分类 Acc | 二分类 Macro-F1 | Fall Recall | Specificity | AUC | 11类 Acc | 11类 Macro-F1 |",
        "|------|-----------|----------------|-------------|-------------|-----|----------|--------------|",
    ]
    method_order = [
        "a4l", "a3l", "a2l", "a1l", "a0l", "fedavg", "tinycfl_full",
        "tcnte_imu_concat", "tcnte_tcnte", "flfd_ts_c1",
    ]
    agg = enriched.get("aggregates", {})
    for m in method_order:
        b = agg.get(f"{m}|binary", {})
        c = agg.get(f"{m}|multiclass", {})
        if not b and not c:
            continue
        lines.append(
            f"| {m.upper()} "
            f"| {_fmt(b.get('accuracy_mean'))}±{_fmt(b.get('accuracy_std'), 2, '')} "
            f"| {_fmt(b.get('macro_f1_mean'))}±{_fmt(b.get('macro_f1_std'), 2, '')} "
            f"| {_fmt(b.get('fall_recall_mean'))}±{_fmt(b.get('fall_recall_std'), 2, '')} "
            f"| {_fmt(b.get('specificity_mean'))}±{_fmt(b.get('specificity_std'), 2, '')} "
            f"| {_fmt(b.get('auc_mean'), 3, '')}±{_fmt(b.get('auc_std'), 3, '')} "
            f"| {_fmt(c.get('accuracy_mean'))}±{_fmt(c.get('accuracy_std'), 2, '')} "
            f"| {_fmt(c.get('macro_f1_mean'))}±{_fmt(c.get('macro_f1_std'), 2, '')} |"
        )
    lines.extend(["", "## 逐 seed 明细（二分类）", ""])
    for m in method_order:
        b = agg.get(f"{m}|binary")
        if not b:
            continue
        lines.append(f"### {m.upper()} binary")
        lines.append("")
        lines.append("| seed | best_round | Acc | Macro-F1 | Fall Recall | Specificity | AUC |")
        lines.append("|------|------------|-----|----------|-------------|-------------|-----|")
        for seed, r in sorted(b.get("per_seed", {}).items(), key=lambda x: int(x[0])):
            lines.append(
                f"| {seed} | {r.get('best_round', '—')} "
                f"| {_fmt(r.get('accuracy'))} | {_fmt(r.get('macro_f1'))} "
                f"| {_fmt(r.get('fall_recall'))} | {_fmt(r.get('specificity'))} "
                f"| {_fmt(r.get('auc'), 4, '')} |"
            )
        lines.append("")

    (gpt / "01_phase7_main_table.md").write_text("\n".join(lines), encoding="utf-8")

    # --- 02 消融 A4L/A1L/A3L ---
    lines = [
        "# 消融对比：A4L vs A1L vs A3L",
        "",
        "Phase7 验证集（dev_v2），best_round 按 Val Acc 选取。",
        "",
        "## 11 类总体指标",
        "",
        "| 方法 | seed | best_round | Acc | Macro-F1 | Macro-P | Macro-R |",
        "|------|------|------------|-----|----------|---------|---------|",
    ]
    for r in sorted(focus_rows, key=lambda x: (x["method"], x["task"], x["seed"] or 0)):
        if r["task"] != "multiclass":
            continue
        lines.append(
            f"| {r['method'].upper()} | {r['seed']} | {r.get('best_round')} "
            f"| {_fmt(r.get('accuracy'))} | {_fmt(r.get('macro_f1'))} "
            f"| {_fmt(r.get('macro_precision'))} | {_fmt(r.get('macro_recall'))} |"
        )
    lines.extend([
        "",
        "## 11 类 per-class F1（%）",
        "",
        "| 方法 | seed | " + " | ".join(ACTIVITY_LABELS) + " |",
        "|------|------|" + "|".join(["---"] * len(ACTIVITY_LABELS)) + "|",
    ])
    for r in sorted(focus_rows, key=lambda x: (x["method"], x["seed"] or 0)):
        if r["task"] != "multiclass":
            continue
        f1s = r.get("per_class_f1") or []
        cells = [_fmt(f, 1) if i < len(f1s) else "—" for i, f in enumerate(f1s)]
        while len(cells) < len(ACTIVITY_LABELS):
            cells.append("—")
        lines.append(f"| {r['method'].upper()} | {r['seed']} | " + " | ".join(cells) + " |")

    lines.extend(["", "## 11 类 per-class F1 均值（跨 3 seeds）", ""])
    for method in ("a4l", "a1l", "a3l"):
        mc = [r for r in focus_rows if r["method"] == method and r["task"] == "multiclass"]
        if not mc:
            continue
        lines.append(f"### {method.upper()}")
        lines.append("")
        lines.append("| 类别 | F1 均值 | F1 标准差 |")
        lines.append("|------|---------|-----------|")
        for ci, label in enumerate(ACTIVITY_LABELS):
            vals = [r["per_class_f1"][ci] for r in mc if len(r.get("per_class_f1") or []) > ci]
            if vals:
                lines.append(
                    f"| {label} | {_fmt(st.mean(vals), 1)} | {_fmt(st.pstdev(vals) if len(vals) > 1 else 0, 1)} |"
                )
        lines.append("")

    lines.extend(["", "## A4L − A1L per-class F1 差值（均值，百分点）", ""])
    a4 = [r for r in focus_rows if r["method"] == "a4l" and r["task"] == "multiclass"]
    a1 = [r for r in focus_rows if r["method"] == "a1l" and r["task"] == "multiclass"]
    if a4 and a1:
        lines.append("| 类别 | A4L | A1L | Δ(A4L−A1L) |")
        lines.append("|------|-----|-----|------------|")
        for ci, label in enumerate(ACTIVITY_LABELS):
            v4 = st.mean([r["per_class_f1"][ci] for r in a4 if len(r.get("per_class_f1") or []) > ci])
            v1 = st.mean([r["per_class_f1"][ci] for r in a1 if len(r.get("per_class_f1") or []) > ci])
            lines.append(f"| {label} | {_fmt(v4, 1)} | {_fmt(v1, 1)} | {_fmt(v4 - v1, 1)} |")
        lines.append("")

    (gpt / "02_ablation_a4l_a1l_a3l.md").write_text("\n".join(lines), encoding="utf-8")

    # --- 03 混淆矩阵 ---
    lines = [
        "# 11 类混淆矩阵（Phase7 Val + final_v2 Test）",
        "",
        "Act1–Act5 通常为 Fall 子类，Act6–Act11 为 ADL。",
        "",
    ]
    for key in sorted(cm_pack.keys()):
        item = cm_pack[key]
        lines.extend([
            f"## {key}",
            "",
            f"- Acc: {_fmt(item.get('accuracy'))} | Macro-F1: {_fmt(item.get('macro_f1'))} | split: {item.get('metric_split')}",
            "",
            _cm_markdown(item["labels"], item["confusion_matrix"]),
            "",
            "**Per-class F1:** " + ", ".join(
                f"{l}={_fmt(f, 1)}" for l, f in zip(item["labels"], item.get("per_class_f1") or [])
            ),
            "",
        ])
    (gpt / "03_confusion_matrices.md").write_text("\n".join(lines), encoding="utf-8")

    # --- 04 final_v2 ---
    lines = [
        "# final_v2 Held-out Test（A4L，Trial3 测试集）",
        "",
        "训练 50 轮，**末轮模型**（round 50）在 Trial3 test 上评估。",
        "",
        "## 汇总",
        "",
    ]
    for task in ("multiclass", "binary"):
        sub = [r for r in final_rows if r["task"] == task]
        if not sub:
            continue
        accs = [r["accuracy"] for r in sub]
        f1s = [r["macro_f1"] for r in sub if r.get("macro_f1") is not None]
        lines.append(f"- **{task}** Acc: {_fmt(st.mean(accs))} ± {_fmt(st.pstdev(accs) if len(accs) > 1 else 0)}")
        if f1s:
            lines.append(f"  - Macro-F1: {_fmt(st.mean(f1s))} ± {_fmt(st.pstdev(f1s) if len(f1s) > 1 else 0)}")
        if task == "binary":
            for r in sub:
                lines.append(
                    f"  - seed {r['seed']}: Acc={_fmt(r['accuracy'])}, "
                    f"Fall Recall={_fmt(r.get('fall_recall'))}, "
                    f"Spec={_fmt(r.get('specificity'))}, AUC={_fmt(r.get('auc'), 4, '')}"
                )
    lines.extend(["", "## 逐 run 明细", ""])
    lines.append("| task | seed | Acc | Macro-F1 | Fall Recall | Specificity | AUC |")
    lines.append("|------|------|-----|----------|-------------|-------------|-----|")
    for r in sorted(final_rows, key=lambda x: (x["task"], x["seed"] or 0)):
        lines.append(
            f"| {r['task']} | {r['seed']} | {_fmt(r.get('accuracy'))} | {_fmt(r.get('macro_f1'))} "
            f"| {_fmt(r.get('fall_recall'))} | {_fmt(r.get('specificity'))} "
            f"| {_fmt(r.get('auc'), 4, '')} |"
        )
    if any(r["task"] == "multiclass" for r in final_rows):
        lines.extend(["", "## final_v2 11类 per-class F1", ""])
        lines.append("| seed | " + " | ".join(ACTIVITY_LABELS) + " |")
        lines.append("|------|" + "|".join(["---"] * len(ACTIVITY_LABELS)) + "|")
        for r in sorted(final_rows, key=lambda x: x["seed"] or 0):
            if r["task"] != "multiclass":
                continue
            f1s = r.get("per_class_f1") or []
            cells = [_fmt(f, 1) if i < len(f1s) else "—" for i, f in enumerate(f1s)]
            lines.append(f"| {r['seed']} | " + " | ".join(cells) + " |")
    (gpt / "04_final_v2_test.md").write_text("\n".join(lines), encoding="utf-8")

    # --- 05 方法实现（复制） ---
    impl_src = ROOT / "code_snippets" / "A4L_implementation.md"
    if impl_src.exists():
        shutil.copy2(impl_src, gpt / "05_a4l_implementation.md")

    # --- 合并单文件（上传 GPT 最方便） ---
    parts = [
        "# UPFall 实验数据包（GPT 可读 · 全文）",
        "",
        "> 由 `build_pack.py` 自动生成。可直接整文件粘贴给 GPT 写实验章/方法章。",
        "",
        "---",
        "",
    ]
    for fname in (
        "01_phase7_main_table.md",
        "02_ablation_a4l_a1l_a3l.md",
        "03_confusion_matrices.md",
        "04_final_v2_test.md",
        "05_a4l_implementation.md",
    ):
        fp = gpt / fname
        if fp.exists():
            parts.append(fp.read_text(encoding="utf-8"))
            parts.extend(["", "---", ""])
    (ROOT / "GPT_ALL_IN_ONE.md").write_text("\n".join(parts), encoding="utf-8")

    index = """# GPT 可读格式索引

**最省事：直接上传或粘贴 `GPT_ALL_IN_ONE.md`（单文件，含全部表格与 A4L 代码说明）**

| 文件 | 用途 |
|------|------|
| `GPT_ALL_IN_ONE.md` | ★ 单文件全集 |
| `gpt/01_phase7_main_table.md` | Phase7 全部方法主表 + 二分类逐 seed |
| `gpt/02_ablation_a4l_a1l_a3l.md` | 消融 per-class F1、A4L−A1L 差值 |
| `gpt/03_confusion_matrices.md` | 11 类混淆矩阵 |
| `gpt/04_final_v2_test.md` | held-out Test 结果 |
| `gpt/05_a4l_implementation.md` | q_cv / RMSAlign / β 公式与代码 |

JSON/CSV 仍在 `summaries/` 目录，GPT 不读时可忽略。
"""
    (gpt / "00_INDEX.md").write_text(index, encoding="utf-8")


def main() -> None:
    for sub in ("summaries", "phase7_results", "phase8_final_v2_a4l", "code_snippets"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)

    phase7_rows = _collect_phase7_runs()

    # 1) 原始 +  enriched summary
    shutil.copy2(PHASE7 / "summaries" / "phase7_upu_summary.json", ROOT / "summaries" / "phase7_upu_summary.json")
    enriched = _enrich_phase7_summary(phase7_rows)
    with open(ROOT / "summaries" / "phase7_upu_summary_enriched.json", "w", encoding="utf-8") as f:
        json.dump(enriched, f, ensure_ascii=False, indent=2)

    # 2) CSV
    base_fields = [
        "phase", "method", "task", "seed", "metric_split", "best_round", "best_val_acc",
        "accuracy", "macro_precision", "macro_recall", "macro_f1",
        "fall_recall", "specificity", "auc", "n_samples", "run_name",
    ]
    mc_fields = base_fields + [f"f1_{a}" for a in ACTIVITY_LABELS]
    _write_csv(ROOT / "summaries" / "phase7_all_runs_metrics.csv", phase7_rows, mc_fields)

    focus_methods = {"a4l", "a1l", "a3l"}
    focus_rows = [r for r in phase7_rows if r["method"] in focus_methods]
    _write_csv(ROOT / "summaries" / "phase7_a4l_a1l_a3l_metrics.csv", focus_rows, mc_fields)

    # 3) 复制 A4L/A1L/A3L result（精简版 + 完整版各一份）
    for method in focus_methods:
        dest = ROOT / "phase7_results" / method
        dest.mkdir(parents=True, exist_ok=True)
        for run_dir in _find_runs(f"{method}_participating_v2fp", PHASE7):
            with open(run_dir / "result.json", encoding="utf-8") as f:
                data = json.load(f)
            name = run_dir.name
            with open(dest / f"{name}_compact.json", "w", encoding="utf-8") as f:
                json.dump(_slim_result(data), f, ensure_ascii=False, indent=2)
            shutil.copy2(run_dir / "result.json", dest / f"{name}_full.json")
            if (run_dir / "run_config.json").exists():
                shutil.copy2(run_dir / "run_config.json", dest / f"{name}_run_config.json")

    # 4) final_v2 A4L 三 seed
    final_dest = ROOT / "phase8_final_v2_a4l"
    final_rows = []
    for run_dir in _find_runs("a4l_final_v2fp", PHASE8):
        row = _extract_run_row(run_dir, "phase8_final_v2")
        if row:
            final_rows.append(row)
        with open(run_dir / "result.json", encoding="utf-8") as f:
            data = json.load(f)
        name = run_dir.name
        with open(final_dest / f"{name}_compact.json", "w", encoding="utf-8") as f:
            json.dump(_slim_result(data), f, ensure_ascii=False, indent=2)
        shutil.copy2(run_dir / "result.json", final_dest / f"{name}_full.json")
        if (run_dir / "run_config.json").exists():
            shutil.copy2(run_dir / "run_config.json", final_dest / f"{name}_run_config.json")

    _write_csv(final_dest / "a4l_final_v2_metrics.csv", final_rows, mc_fields)

    # 5) 混淆矩阵单独 JSON（便于画图）
    cm_pack = {}
    for r in focus_rows + final_rows:
        if r["task"] != "multiclass" or not r.get("confusion_matrix"):
            continue
        key = f"{r['phase']}_{r['method']}_{r['seed']}"
        cm_pack[key] = {
            "labels": ACTIVITY_LABELS,
            "confusion_matrix": r["confusion_matrix"],
            "per_class_f1": r["per_class_f1"],
            "accuracy": r["accuracy"],
            "macro_f1": r["macro_f1"],
            "metric_split": r["metric_split"],
        }
    with open(ROOT / "summaries" / "multiclass_confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(cm_pack, f, ensure_ascii=False, indent=2)

    # 6) A4L 代码说明
    _write_a4l_implementation_md(ROOT / "code_snippets" / "A4L_implementation.md")
    shutil.copy2(CODE, ROOT / "code_snippets" / "fusion_models.py")

    # 7) README
    readme = f"""# 论文实验章打包目录

生成命令：`python experiments/paper_chapter_pack/build_pack.py`

## 目录说明

| 路径 | 内容 |
|------|------|
| `summaries/phase7_upu_summary.json` | Phase7 原始汇总（Acc / Macro-F1） |
| `summaries/phase7_upu_summary_enriched.json` | **推荐**：补全二分类 Fall Recall / Specificity / AUC |
| `summaries/phase7_all_runs_metrics.csv` | Phase7 全部 60 runs 指标表 |
| `summaries/phase7_a4l_a1l_a3l_metrics.csv` | A4L/A1L/A3L 逐 seed 指标（含 per-class F1 列） |
| `summaries/multiclass_confusion_matrices.json` | 11 类混淆矩阵 + per-class F1 |
| `phase7_results/{{a4l,a1l,a3l}}/` | 各 6 runs（3 seed × binary/multiclass）的 result |
| `phase8_final_v2_a4l/` | final_v2 held-out Test：A4L 3 seed × 2 task |
| `code_snippets/A4L_implementation.md` | q_cv / RMSAlign / β 公式与代码对照 |
| `code_snippets/fusion_models.py` | 完整源文件副本 |
| **`GPT_ALL_IN_ONE.md`** | **★ GPT 单文件全集（Markdown，直接粘贴/上传）** |
| `gpt/00_INDEX.md` ~ `gpt/05_*.md` | 分章节 Markdown（可选） |

## 指标说明

- **Phase7 主表**：`metric_split=val_metrics`，dev_v2 验证集，best_round 按 Val Acc 选模。
- **final_v2**：`metric_split=test_metrics`，Trial3 留出测试集，**末轮（round 50）**模型。
- 11 类任务无 Fall Recall/Specificity/AUC（字段为 null）；请用 binary 任务或从混淆矩阵分析 Fall 类（Act1–Act5）。

## Phase7 A4L/A1L/A3L 11类 Val Acc 速查

"""
    for method in ("a4l", "a1l", "a3l"):
        mc = [r for r in focus_rows if r["method"] == method and r["task"] == "multiclass"]
        accs = [r["accuracy"] for r in mc if r["accuracy"] is not None]
        if accs:
            readme += f"- **{method.upper()}**: {st.mean(accs):.2f}% ± {st.pstdev(accs):.2f}% (seeds {[r['seed'] for r in mc]})\n"

    readme += "\n## final_v2 A4L Test 速查\n\n"
    for task in ("multiclass", "binary"):
        sub = [r for r in final_rows if r["task"] == task]
        if not sub:
            continue
        accs = [r["accuracy"] for r in sub]
        parts = [f"s{r['seed']}={r['accuracy']:.2f}%" for r in sub]
        readme += f"- **{task}** Acc: {', '.join(parts)}\n"
        if task == "binary":
            for r in sub:
                readme += f"  - s{r['seed']}: Fall Recall={r['fall_recall']}%, Spec={r['specificity']}%, AUC={r['auc']}\n"

    (ROOT / "README.md").write_text(readme, encoding="utf-8")

    _write_gpt_bundle(enriched, phase7_rows, focus_rows, final_rows, cm_pack)
    print(f"打包完成: {ROOT}")
    print(f"GPT 单文件: {ROOT / 'GPT_ALL_IN_ONE.md'}")


if __name__ == "__main__":
    main()
