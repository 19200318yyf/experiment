#!/usr/bin/env python3
"""0-7 analysis: gating per-class F1, q^(p) descriptors, client-level F1. CPU only."""
from __future__ import annotations

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PHASE19 = Path(__file__).resolve().parents[1]
REPO = PHASE19.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
PHASE15 = REPO / "papers" / "upfall_spectral_fl" / "experiments" / "phase15_macsf_o2_locked" / "runs"
DATA = REPO / "papers" / "upfall_spectral_fl" / "data"
OUT = PHASE19 / "analysis" / "q07"
PLAN_SNIPPET = OUT / "planning_fill.md"

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "proposed"))
sys.path.insert(0, str(CODE / "tools"))

from activity_labels import ACTIVITY_NAMES_ZH  # noqa: E402

CLASS_NAMES = list(ACTIVITY_NAMES_ZH)
FALL_CLASSES = {0, 1, 2, 3, 4}
N_CLASS = 11


def subject_from_event(event_id: str) -> int:
    return int(event_id.split("_")[0][1:])


def fold_from_name(name: str) -> int | None:
    marker = "_A2_f"
    if marker not in name:
        return None
    rest = name.split(marker, 1)[1]
    return int(rest.split("_", 1)[0])


def seed_from_name(name: str) -> int | None:
    if "_s" not in name:
        return None
    try:
        return int(name.rsplit("_s", 1)[1])
    except ValueError:
        return None


def iter_runs(variant: str, stage: str) -> list[Path]:
    found: list[Path] = []
    token = f"_{variant}_"
    for path in sorted(PHASE15.iterdir()):
        if token not in path.name:
            continue
        if stage == "P2" and "phase15_a2" in path.name:
            found.append(path)
        elif stage == "P3" and "phase15_a3" in path.name:
            found.append(path)
        elif stage == "P1" and "phase15_a1" in path.name:
            found.append(path)
    return found


def load_preds(run_dir: Path) -> list[dict]:
    for name in ("test_predictions.json", "val_predictions.json"):
        path = run_dir / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    return []


def confusion(rows: list[dict]) -> np.ndarray:
    mat = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)
    for row in rows:
        mat[int(row["true_label"]), int(row["pred_label"])] += 1
    return mat


def f1_from_confusion(mat: np.ndarray) -> list[dict]:
    out = []
    for k in range(N_CLASS):
        tp = float(mat[k, k])
        fp = float(mat[:, k].sum() - tp)
        fn = float(mat[k, :].sum() - tp)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.append(
            {
                "class": CLASS_NAMES[k],
                "precision": 100.0 * prec,
                "recall": 100.0 * rec,
                "f1": 100.0 * f1,
                "support": int(mat[k, :].sum()),
            }
        )
    return out


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mat = np.zeros((N_CLASS, N_CLASS), dtype=np.int64)
    for t, p in zip(y_true, y_pred, strict=True):
        mat[int(t), int(p)] += 1
    scores = [item["f1"] for item in f1_from_confusion(mat)]
    return float(np.mean(scores))


def per_class_block(variant: str) -> dict:
    rows: list[dict] = []
    used = []
    for run_dir in iter_runs(variant, "P2"):
        preds = load_preds(run_dir)
        if not preds:
            continue
        used.append(run_dir.name)
        rows.extend(preds)
    mat = confusion(rows)
    return {
        "variant": variant,
        "n_runs": len(used),
        "n_events": len(rows),
        "runs": used,
        "per_class": f1_from_confusion(mat),
    }


def client_block(variant: str, stage: str) -> dict:
    by_subject: dict[int, list[float]] = defaultdict(list)
    by_fold_subject: dict[str, list[float]] = defaultdict(list)
    used = []
    for run_dir in iter_runs(variant, stage):
        preds = load_preds(run_dir)
        if not preds:
            continue
        used.append(run_dir.name)
        fold = fold_from_name(run_dir.name)
        by_sid: dict[int, list[dict]] = defaultdict(list)
        for row in preds:
            by_sid[subject_from_event(row["event_id"])].append(row)
        for sid, items in by_sid.items():
            y_true = np.array([int(x["true_label"]) for x in items])
            y_pred = np.array([int(x["pred_label"]) for x in items])
            score = macro_f1(y_true, y_pred)
            by_subject[sid].append(score)
            if fold is not None:
                by_fold_subject[f"fold{fold}_S{sid:02d}"].append(score)
    subjects = []
    for sid in sorted(by_subject):
        vals = by_subject[sid]
        subjects.append(
            {
                "subject": sid,
                "n": len(vals),
                "macro_f1_mean": float(np.mean(vals)),
                "macro_f1_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        )
    folds = []
    for key in sorted(by_fold_subject):
        vals = by_fold_subject[key]
        folds.append(
            {
                "key": key,
                "n": len(vals),
                "macro_f1_mean": float(np.mean(vals)),
                "macro_f1_std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            }
        )
    return {
        "variant": variant,
        "stage": stage,
        "n_runs": len(used),
        "subjects": subjects,
        "fold_subjects": folds,
    }


def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    order = np.argsort(-s)
    y = y[order]
    n_pos = float(y.sum())
    n_neg = float(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    tpr = np.concatenate([[0.0], tps / n_pos, [1.0]])
    fpr = np.concatenate([[0.0], fps / n_neg, [1.0]])
    return float(np.trapezoid(tpr, fpr))


def q_block() -> dict:
    from fusion_models import build_motion_cross_descriptor
    import torch

    qs = []
    labels = []
    for fold in range(5):
        path = DATA / f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos" / "proposed" / "test.pkl"
        with path.open("rb") as handle:
            samples = pickle.load(handle)
        for sample in samples:
            imu = torch.from_numpy(np.asarray(sample["imu"], dtype=np.float32)).unsqueeze(0)
            cam = torch.from_numpy(np.asarray(sample["camera"], dtype=np.float32)).unsqueeze(0)
            with torch.no_grad():
                q = build_motion_cross_descriptor(imu, cam, 4, descriptor_mode="normalized_real")
            qs.append(q.squeeze(0).cpu().numpy())
            labels.append(int(sample["multiclass_label"]))
    q_arr = np.stack(qs, axis=0)
    y = np.array(labels)
    fall = np.array([int(v in FALL_CLASSES) for v in y])
    n_seg, n_dim = q_arr.shape[1], q_arr.shape[2]
    fall_vs_adl = []
    class_means = []
    for seg in range(n_seg):
        for dim in range(n_dim):
            values = q_arr[:, seg, dim]
            fall_vals = values[fall == 1]
            adl_vals = values[fall == 0]
            auc = roc_auc(fall, values)
            auc_abs = roc_auc(fall, np.abs(values))
            fall_vs_adl.append(
                {
                    "segment": seg,
                    "dim": dim,
                    "fall_mean": float(fall_vals.mean()),
                    "fall_std": float(fall_vals.std()),
                    "adl_mean": float(adl_vals.mean()),
                    "adl_std": float(adl_vals.std()),
                    "mean_diff": float(fall_vals.mean() - adl_vals.mean()),
                    "auc_raw": auc,
                    "auc_abs": auc_abs,
                }
            )
    for cls in range(N_CLASS):
        mask = y == cls
        class_means.append(
            {
                "class": CLASS_NAMES[cls],
                "n": int(mask.sum()),
                "mean": q_arr[mask].mean(axis=0).tolist() if mask.any() else [],
            }
        )
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
        for seg, ax in enumerate(axes.ravel()):
            data = [q_arr[fall == 1, seg, :].ravel(), q_arr[fall == 0, seg, :].ravel()]
            ax.boxplot(data, labels=["跌倒", "ADL"], showfliers=False)
            ax.set_title(f"片段 {seg + 1}")
            ax.set_ylabel("q^(p) 各维")
        fig.suptitle("P2 测试集：归一化共谱实部（5 维合并）")
        fig.tight_layout()
        fig.savefig(OUT / "q_fall_vs_adl_segments.png", dpi=140)
        plt.close(fig)

        fig, axes = plt.subplots(1, 5, figsize=(14, 3.6), sharey=True)
        for dim, ax in enumerate(axes):
            ax.boxplot([q_arr[fall == 1, :, dim].ravel(), q_arr[fall == 0, :, dim].ravel()], labels=["跌倒", "ADL"], showfliers=False)
            ax.set_title(f"维 {dim}")
        fig.suptitle("P2 测试集：q^(p) 逐维（4 片段合并）")
        fig.tight_layout()
        fig.savefig(OUT / "q_fall_vs_adl_dims.png", dpi=140)
        plt.close(fig)
        plots = ["q_fall_vs_adl_segments.png", "q_fall_vs_adl_dims.png"]
    except Exception as exc:
        plots = [f"plot_failed: {exc}"]

    ranked = sorted(fall_vs_adl, key=lambda x: -abs(x["mean_diff"]))
    return {
        "n_events": int(len(y)),
        "shape": list(q_arr.shape),
        "n_segments": n_seg,
        "n_dims": n_dim,
        "fall_vs_adl": fall_vs_adl,
        "top_mean_diff": ranked[:8],
        "class_means": class_means,
        "plots": plots,
        "note": "描述子由原始 IMU/视频运动能量算出，不加载模型。P2 五折测试集合并（每折事件计一次）。",
    }


def fmt(v: float) -> str:
    return f"{v:.2f}"


def write_planning_snippet(gating: dict, macsf: dict, q: dict, clients: dict) -> None:
    lines = ["## 0-7 自动填表草稿（勿直接当终稿以外的口径）", "", "### 表 XVIII 时域门控 F1", "", "| 类别 | MACSF F1 | 时域门控 F1 | Δ |", "| --- | --- | --- | --- |"]
    macsf_map = {item["class"]: item["f1"] for item in macsf["per_class"]}
    for item in gating["per_class"]:
        m = macsf_map[item["class"]]
        lines.append(f"| {item['class']} | {fmt(m)} | {fmt(item['f1'])} | {fmt(m - item['f1'])} |")
    lines += ["", f"门控合计事件 {gating['n_events']} / {gating['n_runs']} runs；MACSF {macsf['n_events']} / {macsf['n_runs']} runs。", "", "### T-q 读数", ""]
    top = q["top_mean_diff"][0]
    lines.append(
        f"P2 测试 {q['n_events']} 事件。跌倒 vs ADL 均值差最大的是片段 {top['segment']+1} 维 {top['dim']}："
        f"跌倒 {top['fall_mean']:.3f} / ADL {top['adl_mean']:.3f}（差 {top['mean_diff']:.3f}，AUC {top['auc_raw']:.3f}）。"
    )
    lines += ["", "### T-cli P2（MACSF，按受试者 Macro-F1 均值）", "", "| 受试者 | Macro-F1 |", "| --- | --- |"]
    p2 = clients["A4PLR_P2"]
    for item in p2["subjects"]:
        lines.append(f"| S{item['subject']:02d} | {fmt(item['macro_f1_mean'])} |")
    fold3 = [x for x in p2["fold_subjects"] if x["key"].startswith("fold3_")]
    if fold3:
        lines += ["", "Fold 3 未见受试者："]
        for item in fold3:
            lines.append(f"- {item['key']}: {fmt(item['macro_f1_mean'])}")
    PLAN_SNIPPET.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    gating = per_class_block("A1L")
    macsf = per_class_block("A4PLR")
    clients = {
        "A4PLR_P2": client_block("A4PLR", "P2"),
        "A1L_P2": client_block("A1L", "P2"),
        "A4PLR_P3": client_block("A4PLR", "P3"),
        "A1L_P3": client_block("A1L", "P3"),
        "A4PLR_P1": client_block("A4PLR", "P1"),
        "A1L_P1": client_block("A1L", "P1"),
    }
    q = q_block()
    payload = {"gating_p2": gating, "macsf_p2": macsf, "clients": clients, "q": q}
    (OUT / "q07_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_planning_snippet(gating, macsf, q, clients)
    print(f"wrote {OUT / 'q07_summary.json'}")
    print(f"wrote {PLAN_SNIPPET}")
    print("gating F1:", [round(x["f1"], 2) for x in gating["per_class"]])


if __name__ == "__main__":
    main()
