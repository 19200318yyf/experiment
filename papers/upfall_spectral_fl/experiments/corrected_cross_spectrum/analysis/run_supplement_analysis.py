#!/usr/bin/env python3
"""补全清单 §1.2：收敛曲线、混淆矩阵、per-class、推理 profile、环境表。"""
from __future__ import annotations

import json
import platform
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

# 项目 code 路径
PAPER = Path(__file__).resolve().parents[3]
CODE = PAPER / "code"
sys.path.insert(0, str(CODE))

from proposed.fusion_models import build_fusion_model  # noqa: E402
from tools.constants import ALIGN_STEPS, TIME_STEPS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
P7 = PAPER / "experiments" / "phase7_unified" / "runs"
OUT = Path(__file__).resolve().parent
PACK = PAPER / "experiments" / "paper_chapter_pack"

ACT = [f"Act{i + 1}" for i in range(11)]
FALL = {f"Act{i}" for i in range(1, 6)}
METHOD_LABELS = {
    "a1l": "A1L 时域主干",
    "a4pl": "A4PL 普通注入",
    "a4nr": "A4NR 去RMS",
    "a4l": "A4L 完整",
}
CONVERGE_METHODS = ["a1l", "a4pl", "a4nr", "a4l"]
VARIANT_MAP = {"a1l": "A1L", "a4l": "A4L", "a4pl": "A4PL", "a4nr": "A4NR"}


def _load_result(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _find_runs(method: str, task: str = "multiclass", split: str = "val") -> list[Path]:
    """split=val → participating_v2fp；split=test → final_v2fp。"""
    proto = "participating_v2fp" if split == "val" else "final_v2fp"
    prof = "qcvnorm_v2fp" if split == "val" else "qcvnorm_finalv2"
    if method == "a1l":
        prof = "v2fp"
        base = P7
    else:
        base = RUNS
    pat = f"*_{method}_{proto}_{task}_s*_{prof}"
    if method == "a1l":
        pat = f"*_{method}_{proto}_{task}_s*_r50lin_v2fp"
    return sorted(p for p in base.glob(f"{pat}/result.json"))


def _round_acc_series(rp: Path) -> list[float]:
    data = _load_result(rp)
    hist = data.get("round_history") or []
    return [float(h.get("val_accuracy", float("nan"))) for h in hist]


def _mean_std_curves(series_list: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    arr = np.array(series_list, dtype=float)
    rounds = np.arange(1, arr.shape[1] + 1)
    return rounds, np.nanmean(arr, axis=0), np.nanstd(arr, axis=0)


def plot_convergence() -> Path:
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Serif CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = {"a1l": "#666666", "a4pl": "#e67e22", "a4nr": "#3498db", "a4l": "#c0392b"}
    for method in CONVERGE_METHODS:
        paths = _find_runs(method, "multiclass", "val")
        if not paths:
            continue
        series = [_round_acc_series(p) for p in paths]
        rnd, mean, std = _mean_std_curves(series)
        label = METHOD_LABELS[method]
        if method == "a1l":
            label += " (Phase7)"
        ax.plot(rnd, mean, label=label, color=colors[method], linewidth=2)
        ax.fill_between(rnd, mean - std, mean + std, color=colors[method], alpha=0.15)
    ax.set_xlabel("通信轮次")
    ax.set_ylabel("Trial2 验证集 Accuracy (%)")
    ax.set_title("11 类 dev Val 收敛曲线（3 seed 均值 ± 标准差）")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, 50)
    out = OUT / "convergence_multiclass_val.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_beta_residual() -> Path:
    paths = _find_runs("a4l", "multiclass", "val")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for rp in paths:
        seed = rp.parent.name.split("_s")[1].split("_")[0]
        hist = _load_result(rp).get("round_history") or []
        rnd = [h["round"] for h in hist]
        beta = [abs((h.get("fusion_stats") or {}).get("beta") or 0) for h in hist]
        rr = [(h.get("fusion_stats") or {}).get("residual_ratio") or 0 for h in hist]
        axes[0].plot(rnd, beta, label=f"seed {seed}", alpha=0.85)
        axes[1].plot(rnd, rr, label=f"seed {seed}", alpha=0.85)
    axes[0].set_title("|β| 随轮次变化 (A4L)")
    axes[0].set_xlabel("轮次")
    axes[0].set_ylabel("|β|")
    axes[1].set_title("residual_ratio 随轮次变化 (A4L)")
    axes[1].set_xlabel("轮次")
    axes[1].set_ylabel("residual_ratio")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    out = OUT / "beta_residual_curves.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _per_class_metrics(cm: np.ndarray) -> list[dict]:
    rows = []
    for c in range(cm.shape[0]):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        rows.append({
            "precision": 100 * prec,
            "recall": 100 * rec,
            "f1": 100 * f1,
            "support": int(cm[c, :].sum()),
        })
    return rows


def _cm_markdown(labels: list[str], cm: list[list[int]]) -> str:
    arr = np.asarray(cm, int)
    header = "| 真实 \\ 预测 | " + " | ".join(labels) + " |"
    sep = "|" + "|".join(["---"] * (len(labels) + 1)) + "|"
    body = []
    for i, row in enumerate(arr):
        body.append("| " + labels[i] + " | " + " | ".join(str(x) for x in row) + " |")
    return "\n".join([header, sep] + body)


def build_confusion_md() -> Path:
    lines = [
        "# 11 类混淆矩阵与 per-class 指标",
        "",
        "dev Val（Trial2），Act1–Act5=Fall，Act6–Act11=ADL。",
        "",
    ]
    methods = [("a1l", "Phase7"), ("a4pl", "corrected"), ("a4nr", "corrected"), ("a4l", "corrected")]
    all_metrics = {}
    for method, src in methods:
        paths = _find_runs(method, "multiclass", "val")
        if not paths:
            continue
        lines.append(f"## {METHOD_LABELS[method]} ({src})")
        lines.append("")
        cms = []
        for rp in paths:
            cfg = json.loads((rp.parent / "run_config.json").read_text(encoding="utf-8"))
            seed = cfg["seed"]
            vm = _load_result(rp).get("val_metrics") or {}
            cm = vm.get("confusion_matrix")
            if not cm:
                continue
            cms.append(np.asarray(cm, int))
            pcm = _per_class_metrics(np.asarray(cm, int))
            lines.append(f"### seed {seed} — Acc {vm.get('accuracy', 0):.2f}%")
            lines.append("")
            lines.append(_cm_markdown(ACT, cm))
            lines.append("")
            lines.append("| 类别 | 类型 | P | R | F1 | support |")
            lines.append("|------|------|---|---|---|---------|")
            for a, m in zip(ACT, pcm):
                typ = "Fall" if a in FALL else "ADL"
                lines.append(
                    f"| {a} | {typ} | {m['precision']:.1f}% | {m['recall']:.1f}% | {m['f1']:.1f}% | {m['support']} |"
                )
            lines.append("")
        if cms:
            summed = sum(cms)
            pcm = _per_class_metrics(summed)
            acc = 100 * np.trace(summed) / max(summed.sum(), 1)
            all_metrics[method] = {"acc": acc, "per_class": pcm, "cm": summed.tolist()}
            lines.append(f"### 三 seed 混淆矩阵求和（合计 Acc≈{acc:.2f}%）")
            lines.append("")
            lines.append(_cm_markdown(ACT, summed.tolist()))
            lines.append("")
            lines.append("| 类别 | P | R | F1 |")
            lines.append("|------|---|---|---|")
            for a, m in zip(ACT, pcm):
                lines.append(f"| {a} | {m['precision']:.1f}% | {m['recall']:.1f}% | {m['f1']:.1f}% |")
            lines.append("")
    out = OUT / "confusion_matrices.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    (OUT / "per_class_aggregated.json").write_text(
        json.dumps(all_metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def profile_models() -> dict:
    device_cpu = torch.device("cpu")
    device_gpu = torch.device("cuda") if torch.cuda.is_available() else None
    imu = torch.randn(1, TIME_STEPS, 6)
    cam = torch.randn(1, ALIGN_STEPS, 1280)
    results = {}
    for method, variant in VARIANT_MAP.items():
        model = build_fusion_model(variant, 11)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
        entry = {
            "variant": variant,
            "trainable_params": trainable,
            "total_params": total,
            "model_size_mb": round(size_mb, 4),
        }
        for dev_name, dev in [("cpu", device_cpu)] + ([("cuda", device_gpu)] if device_gpu else []):
            m = model.to(dev).eval()
            x_i, x_c = imu.to(dev), cam.to(dev)
            with torch.no_grad():
                for _ in range(10):
                    m(x_i, x_c)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                n = 200
                for _ in range(n):
                    m(x_i, x_c)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                elapsed_ms = (time.perf_counter() - t0) / n * 1000
            entry[f"latency_ms_{dev_name}"] = round(elapsed_ms, 4)
        results[method] = entry
    return results


def collect_environment() -> dict:
    env = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        env["cuda_version"] = torch.version.cuda
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["gpu_count"] = torch.cuda.device_count()
    try:
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if smi.stdout.strip():
            env["nvidia_smi"] = smi.stdout.strip().split("\n")
    except Exception:
        pass
    try:
        import sklearn
        env["sklearn"] = sklearn.__version__
    except ImportError:
        pass
    env["training_config"] = {
        "optimizer": "Adam",
        "lr": 0.001,
        "batch_size": 4,
        "local_epochs": 3,
        "rounds": 50,
        "clients_per_round": 12,
        "grad_clip_max_norm": 1.0,
        "imu_shape": f"[B,{TIME_STEPS},6]",
        "video_shape": f"[B,{ALIGN_STEPS},1280]",
        "num_segments": 8,
        "rfft_bins_per_segment": 5,
        "q_cv_shape": "[B,4,10]",
    }
    return env


def comm_summary() -> dict:
    rp = next(RUNS.glob("*a4l_participating_v2fp_multiclass_s42*/comm_profile.json"))
    comm = json.loads(rp.read_text(encoding="utf-8"))
    rounds = comm.get("rounds") or []
    total = sum(r.get("total_bytes", 0) for r in rounds)
    up = sum(r.get("upload_bytes", 0) for r in rounds)
    down = sum(r.get("download_bytes", 0) for r in rounds)
    return {
        "rounds": len(rounds),
        "cumulative_total_mb": round(total / 1e6, 2),
        "cumulative_upload_mb": round(up / 1e6, 2),
        "cumulative_download_mb": round(down / 1e6, 2),
        "per_round_avg_mb": round(total / max(len(rounds), 1) / 1e6, 2),
    }


def write_gpt_corrected_section() -> Path:
    """写入 paper_chapter_pack/gpt/06_corrected_qcv.md。"""
    rows = []
    for rp in sorted(RUNS.glob("*/result.json")):
        d = _load_result(rp)
        cfg = json.loads((rp.parent / "run_config.json").read_text(encoding="utf-8"))
        vm = d.get("val_metrics") or d.get("test_metrics") or {}
        split = "test" if d.get("test_metrics") else "val"
        rows.append({
            "method": d["method"], "task": d["task"], "split": split,
            "seed": cfg["seed"], "acc": vm.get("accuracy"), "f1": vm.get("macro_f1"),
            "fall_recall": vm.get("fall_recall"), "spec": vm.get("specificity"), "auc": vm.get("auc"),
        })

    def agg(method, task, split):
        sub = [r for r in rows if r["method"] == method and r["task"] == task and r["split"] == split]
        accs = [r["acc"] for r in sub if r["acc"] is not None]
        f1s = [r["f1"] for r in sub if r["f1"] is not None]
        if not accs:
            return None
        return {
            "acc": f"{st.mean(accs):.2f}±{st.pstdev(accs) if len(accs) > 1 else 0:.2f}",
            "f1": f"{st.mean(f1s):.2f}±{st.pstdev(f1s) if len(f1s) > 1 else 0:.2f}",
        }

    lines = [
        "# 修正 q_cv 补充实验（corrected_cross_spectrum）",
        "",
        "> **重要**：Phase7 旧 A4L（退化 rho q_cv）数值已作废，论文主方法请引用本节。",
        "",
        "## q_cv 新定义",
        "",
        "```text",
        "S_norm = (F_i * conj(F_v)) / (||F_i|| * ||F_v|| + eps)",
        "q_cv = concat(real(S_norm), imag(S_norm))  → [B,4,10]",
        "```",
        "",
        "run_profile: `r50lin_qcvnorm_v2fp` (dev) / `r50lin_qcvnorm_finalv2` (held-out)",
        "",
        "## 11 类 dev Val 消融（Trial2）",
        "",
        "| 配置 | CLI | Acc mean±std | Macro-F1 | 备注 |",
        "|------|-----|--------------|----------|------|",
    ]
    a1l_paths = _find_runs("a1l")
    if a1l_paths:
        accs = [_load_result(p)["best_val_acc"] for p in a1l_paths]
        a1l_acc = f"{st.mean(accs):.2f}±{st.pstdev(accs) if len(accs) > 1 else 0:.2f}"
    else:
        a1l_acc = "—"
    lines.append(f"| A 时域主干 | a1l | {a1l_acc}% | — | Phase7 复用 |")
    for method, label in [("a4pl", "B 普通注入"), ("a4nr", "C 去RMS"), ("a4l", "D 完整")]:
        a = agg(method, "multiclass", "val")
        if a:
            lines.append(f"| {label} | {method} | {a['acc']}% | {a['f1']}% | 本次重跑 |")
    lines.extend(["", "## A4L 二分类 dev Val", ""])
    a = agg("a4l", "binary", "val")
    if a:
        sub = [r for r in rows if r["method"] == "a4l" and r["task"] == "binary" and r["split"] == "val"]
        fr = st.mean([r["fall_recall"] for r in sub])
        sp = st.mean([r["spec"] for r in sub])
        au = st.mean([r["auc"] for r in sub if r["auc"]])
        lines.append(f"- Acc {a['acc']}%, Macro-F1 {a['f1']}%")
        lines.append(f"- Fall Recall {fr:.2f}%, Specificity {sp:.2f}%, AUC {au:.4f}")
    lines.extend(["", "## Trial3 独立测试（A4L final_v2）", ""])
    for task in ("multiclass", "binary"):
        a = agg("a4l", task, "test")
        if a:
            lines.append(f"- **{task}**: Acc {a['acc']}%, Macro-F1 {a['f1']}%")
    lines.extend([
        "",
        "## 相对旧 Phase7 A4L（作废）",
        "",
        "| 任务 | 旧 A4L (退化q_cv) | 新 A4L (修正q_cv) |",
        "|------|------------------|------------------|",
    ])
    old_mc = agg_from_phase7("a4l", "multiclass")
    new_mc = agg("a4l", "multiclass", "val")
    old_bin = agg_from_phase7("a4l", "binary")
    new_bin = agg("a4l", "binary", "val")
    lines.append(f"| 11类 Val | {old_mc} | {new_mc['acc'] if new_mc else '—'}% |")
    lines.append(f"| 二分类 Val | {old_bin} | {new_bin['acc'] if new_bin else '—'}% |")
    lines.extend([
        "",
        "详细逐 seed 表见 `corrected_cross_spectrum/实验结果报告.md`。",
    ])
    dest = PACK / "gpt" / "06_corrected_qcv.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines), encoding="utf-8")
    return dest


def agg_from_phase7(method: str, task: str) -> str:
    accs = []
    for rp in P7.glob(f"*_{method}_participating_v2fp_{task}_s*_r50lin_v2fp/result.json"):
        accs.append(_load_result(rp)["best_val_acc"])
    if not accs:
        return "—"
    return f"{st.mean(accs):.2f}±{st.pstdev(accs) if len(accs) > 1 else 0:.2f}%"


def append_gpt_all_in_one(corrected_md: Path) -> None:
    gpt = PACK / "GPT_ALL_IN_ONE.md"
    marker = "# 修正 q_cv 补充实验"
    text = corrected_md.read_text(encoding="utf-8")
    if gpt.exists():
        body = gpt.read_text(encoding="utf-8")
        if marker in body:
            pre = body.split(marker)[0].rstrip()
            gpt.write_text(pre + "\n\n---\n\n" + text + "\n", encoding="utf-8")
        else:
            # 插在 Phase7 主表之前，优先使用新结果
            parts = body.split("---", 2)
            if len(parts) >= 2:
                header = parts[0] + "---\n\n" + text + "\n\n---\n\n" + "---".join(parts[1:])
                gpt.write_text(header, encoding="utf-8")
            else:
                gpt.write_text(text + "\n\n" + body, encoding="utf-8")
    else:
        gpt.write_text(text, encoding="utf-8")


def patch_report(
    conv_png: Path,
    beta_png: Path,
    conf_md: Path,
    compute: dict,
    env: dict,
    comm: dict,
) -> None:
    report = ROOT / "实验结果报告.md"
    text = report.read_text(encoding="utf-8")

    # 更新 §13 待补
    replacements = {
        "| 收敛曲线 mean±std | ⏳ 需从 round_history 绘图 |": f"| 收敛曲线 mean±std | ✅ `analysis/{conv_png.name}` |",
        "| 混淆矩阵 / per-class | ⏳ extract.json + 待绘图 |": f"| 混淆矩阵 / per-class | ✅ `analysis/{conf_md.name}` |",
        "| 推理 MACs/时延 | ⏳ 待 profile |": "| 推理 MACs/时延 | ✅ `analysis/compute_profile.json`（参数量+CPU/GPU 时延） |",
        "| 软硬件环境表 | ⏳ 待补 GPU/CUDA 版本 |": "| 软硬件环境表 | ✅ `analysis/environment.json` + 下文 §18 |",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    supplement = f"""

---

## 18. 软硬件环境（§2.3）

| 项目 | 值 |
|------|-----|
| 操作系统 | {env.get('platform', '—')} |
| Python | {env.get('python')} |
| PyTorch | {env.get('pytorch')} |
| CUDA | {env.get('cuda_version', 'N/A')} |
| GPU | {env.get('gpu_name', 'N/A')} |
| 优化器 | Adam, lr=1e-3 |
| batch_size | 4 |
| local_epochs | 3 |
| 梯度裁剪 | max_norm=1.0 |
| IMU 输入 | {env['training_config']['imu_shape']} |
| 视频特征 | {env['training_config']['video_shape']} |
| 段数 / rFFT | {env['training_config']['num_segments']} 段 × {env['training_config']['rfft_bins_per_segment']} 频点 |

---

## 19. 收敛曲线（§8.2）

![11类 Val 收敛曲线](analysis/{conv_png.name})

- 横轴：FedAvg 通信轮次（1–50）
- 纵轴：Trial2 验证集 11 类 Accuracy
- 阴影：3 seed 标准差
- A1L 来自 Phase7 复用；A4PL/A4NR/A4L 为修正 q_cv 重跑

![beta 与 residual_ratio](analysis/{beta_png.name})

---

## 20. 推理与通信 profile（§10–11）

### 20.1 参数量与单样本推理时延

| 方法 | 可训练参数 | 模型体积 (MB) | CPU 时延 (ms) | GPU 时延 (ms) |
|------|-----------|--------------|--------------|--------------|
"""
    a1 = compute.get("a1l", {})
    a4 = compute.get("a4l", {})
    supplement += (
        f"| A1L | {a1.get('trainable_params', '—'):,} | {a1.get('model_size_mb', '—')} "
        f"| {a1.get('latency_ms_cpu', '—')} | {a1.get('latency_ms_cuda', '—')} |\n"
    )
    supplement += (
        f"| A4L/A4PL/A4NR | {a4.get('trainable_params', '—'):,} | {a4.get('model_size_mb', '—')} "
        f"| {a4.get('latency_ms_cpu', '—')} | {a4.get('latency_ms_cuda', '—')} |\n"
    )
    supplement += f"""
注：时延为 batch=1、200 次前向均值；MACs 未单独统计（结构与 A1L 相比仅多 Linear(10→128)+LN）。

### 20.2 联邦通信（A4L，50 轮）

| 指标 | 值 |
|------|-----|
| 累计总通信量 | {comm['cumulative_total_mb']} MB |
| 累计上传 | {comm['cumulative_upload_mb']} MB |
| 累计下载 | {comm['cumulative_download_mb']} MB |
| 每轮平均 | {comm['per_round_avg_mb']} MB |

---

## 21. 混淆矩阵与 per-class 指标

完整表格见 [`analysis/confusion_matrices.md`](analysis/confusion_matrices.md)（含各 seed 及三 seed 求和汇总）。

"""
    # 插入 A4L 三 seed 求和 per-class 摘要
    pcm_path = OUT / "per_class_aggregated.json"
    if pcm_path.exists():
        pcm = json.loads(pcm_path.read_text(encoding="utf-8"))
        if "a4l" in pcm:
            supplement += "### A4L 三 seed 混淆矩阵求和 — per-class F1\n\n"
            supplement += "| 类别 | F1 |\n|------|----|\n"
            for a, m in zip(ACT, pcm["a4l"]["per_class"]):
                supplement += f"| {a} | {m['f1']:.1f}% |\n"
            supplement += "\n"

    if "## 18. 软硬件环境" not in text:
        text = text.rstrip() + supplement
    else:
        # 已 patch 过则替换 §18 之后
        text = text.split("## 18. 软硬件环境")[0].rstrip() + supplement

    # §16 checklist 更新
    text = text.replace(
        "| 11 类类别名称和混淆矩阵已补齐 | ⏳ 部分（§9 per-class F1；完整 CM 待绘图） |",
        "| 11 类类别名称和混淆矩阵已补齐 | ✅ §9 + §21 + analysis/confusion_matrices.md |",
    )
    text = text.replace(
        "| 收敛曲线使用三种子均值与标准差 | ⏳ 待绘图 |",
        "| 收敛曲线使用三种子均值与标准差 | ✅ §19 |",
    )
    text = text.replace(
        "| 参数量、时延和通信量已统计 | ⏳ 参数量/通信 ✅；时延/MACs 待补 |",
        "| 参数量、时延和通信量已统计 | ✅ §20 |",
    )

    report.write_text(text, encoding="utf-8")


def main() -> None:
    print("绘制收敛曲线…")
    conv = plot_convergence()
    beta = plot_beta_residual()
    print("生成混淆矩阵…")
    conf = build_confusion_md()
    print("推理 profile…")
    compute = profile_models()
    (OUT / "compute_profile.json").write_text(
        json.dumps(compute, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("收集环境…")
    env = collect_environment()
    (OUT / "environment.json").write_text(
        json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    comm = comm_summary()
    (OUT / "comm_summary.json").write_text(
        json.dumps(comm, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("更新 GPT 数据包…")
    gpt_md = write_gpt_corrected_section()
    append_gpt_all_in_one(gpt_md)
    print("更新实验结果报告…")
    patch_report(conv, beta, conf, compute, env, comm)
    print("完成:")
    print(f"  - {conv}")
    print(f"  - {beta}")
    print(f"  - {conf}")
    print(f"  - {OUT / 'compute_profile.json'}")
    print(f"  - {OUT / 'environment.json'}")
    print(f"  - {gpt_md}")
    print(f"  - {PACK / 'GPT_ALL_IN_ONE.md'}")


if __name__ == "__main__":
    main()
