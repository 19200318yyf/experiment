"""将 Phase7 UPU 汇总结果写回 experiments/实验总结.md。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

PHASE7 = Path(__file__).resolve().parents[1]
SUMMARY_JSON = PHASE7 / "summaries" / "phase7_upu_summary.json"
DOC = PHASE7.parent / "实验总结.md"
MARKER_START = "<!-- PHASE7_UPU_RESULTS_START -->"
MARKER_END = "<!-- PHASE7_UPU_RESULTS_END -->"


def _fmt(v: float | None, std: float | None = None) -> str:
    if v is None:
        return "—"
    if std is not None and std > 0:
        return f"{v:.2f}±{std:.2f}%"
    return f"{v:.2f}%"


def _build_section(data: dict) -> str:
    agg = data.get("aggregate", {})
    n = data.get("n_runs", 0)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    tier_a_methods = [
        ("fedavg", "FedAvg"),
        ("tinycfl_full", "TinyCFL-full"),
        ("A0L", "A0L"),
        ("A1L", "A1L"),
        ("A2L", "A2L"),
        ("A3L", "A3L"),
        ("A4L", "A4L"),
        ("flfd_ts_c1", "FL-FD TS+C1"),
    ]
    tier_b_methods = [
        ("tcnte_tcnte", "TCNTE"),
        ("tcnte_tcnte", "TCNTE"),
        ("tcnte_imu_concat", "TCNTE+IMU concat"),
    ]

    def lookup(method_keys: list[tuple], task: str) -> str:
        for key, _ in method_keys:
            for mk, v in agg.items():
                if v["task"] != task:
                    continue
                m = v["method"].lower()
                if key.lower() == "flfd_ts_c1" and "flfd" in m:
                    return _fmt(v["accuracy_mean"], v["accuracy_std"])
                if key.lower() == "tinycfl_full" and "tinycfl" in m:
                    return _fmt(v["accuracy_mean"], v["accuracy_std"])
                if key.lower() in m or m == key.lower():
                    return _fmt(v["accuracy_mean"], v["accuracy_std"])
        return "—"

    lines = [
        MARKER_START,
        "",
        "## 16. Phase7 UPU 统一协议实验结果",
        "",
        f"> 最后更新：{ts} · run_profile: `r50lin_v2fp` · 协议: `protocol_dev_v2_fallpos` · 已完成 run: **{n}**",
        "",
        "**统一设定**：50 轮 FedAvg（TCNTE 为集中 50 epoch）· Linear 头（Proposed A*L）· Val **Accuracy** 选模 · seeds 42/43/44",
        "",
        "### 16.1 Tier-A 主表（dev_v2 · 联邦）",
        "",
        "**二分类 Accuracy：**",
        "",
        "| 方法 | Accuracy (mean±std) |",
        "|------|---------------------|",
    ]
    seen = set()
    for key, label in tier_a_methods:
        if label in seen:
            continue
        seen.add(label)
        lines.append(f"| {label} | {lookup([(key, label)], 'binary')} |")

    lines += [
        "",
        "**11 类 Accuracy：**",
        "",
        "| 方法 | Accuracy (mean±std) | Macro-F1 (mean±std) |",
        "|------|---------------------|---------------------|",
    ]
    seen = set()
    for key, label in tier_a_methods:
        if label in seen:
            continue
        seen.add(label)
        acc_str = "—"
        f1_str = "—"
        for mk, v in agg.items():
            if v["task"] != "multiclass":
                continue
            m = v["method"].lower()
            if key.lower() in m or m == key.lower():
                acc_str = _fmt(v["accuracy_mean"], v["accuracy_std"])
                f1_str = _fmt(v["macro_f1_mean"], v["macro_f1_std"])
                break
        lines.append(f"| {label} | {acc_str} | {f1_str} |")

    lines += [
        "",
        "### 16.2 Tier-B 附属表（同划分 · 集中式）",
        "",
        "| 方法 | 二分类 Acc | 11 类 Acc | 11 类 Macro-F1 |",
        "|------|-----------|----------|----------------|",
    ]
    for key, label in [("tcnte_tcnte", "TCNTE"), ("tcnte_imu_concat", "TCNTE+IMU concat")]:
        b_acc = "—"
        m_acc = "—"
        m_f1 = "—"
        for mk, v in agg.items():
            mname = v["method"].lower()
            if v["task"] == "binary" and key == "tcnte_tcnte" and mname in ("tcnte_tcnte", "tcnte"):
                b_acc = _fmt(v["accuracy_mean"], v["accuracy_std"])
            if v["task"] == "binary" and key == "tcnte_imu_concat" and "imu_concat" in mname:
                b_acc = _fmt(v["accuracy_mean"], v["accuracy_std"])
            if v["task"] == "multiclass" and key == "tcnte_tcnte" and mname in ("tcnte_tcnte", "tcnte"):
                m_acc = _fmt(v["accuracy_mean"], v["accuracy_std"])
                m_f1 = _fmt(v["macro_f1_mean"], v["macro_f1_std"])
            if v["task"] == "multiclass" and key == "tcnte_imu_concat" and "imu_concat" in mname:
                m_acc = _fmt(v["accuracy_mean"], v["accuracy_std"])
                m_f1 = _fmt(v["macro_f1_mean"], v["macro_f1_std"])
        lines.append(f"| {label} | {b_acc} | {m_acc} | {m_f1} |")

    lines += [
        "",
        "### 16.3 与 phase6（dev_v1）对照",
        "",
        "| 方法 | phase6 11类 Acc | phase7 UPU 11类 Acc | 差异 |",
        "|------|----------------|---------------------|------|",
        "| A4L | 91.26% | "
        + lookup([("A4L", "A4L")], "multiclass")
        + " | 预期 <1%（仅标签极性） |",
        "",
        "原始汇总：`experiments/phase7_unified/summaries/phase7_upu_summary.json`",
        "",
        MARKER_END,
        "",
    ]
    return "\n".join(lines)


def main():
    if not SUMMARY_JSON.exists():
        block = (
            f"{MARKER_START}\n\n"
            "## 16. Phase7 UPU 统一协议实验结果\n\n"
            "> 状态：**运行中** — 结果将在队列完成后自动更新。\n\n"
            f"{MARKER_END}\n"
        )
    else:
        with open(SUMMARY_JSON, encoding="utf-8") as f:
            data = json.load(f)
        block = _build_section(data)

    text = DOC.read_text(encoding="utf-8")
    if MARKER_START in text and MARKER_END in text:
        pre = text.split(MARKER_START)[0]
        post = text.split(MARKER_END)[1]
        new_text = pre + block + post.lstrip("\n")
    else:
        # 插入到版本记录之前
        anchor = "## 15. 版本记录"
        if anchor in text:
            new_text = text.replace(anchor, block + anchor)
        else:
            new_text = text.rstrip() + "\n\n" + block

    DOC.write_text(new_text, encoding="utf-8")
    print(f"已更新 {DOC}")


if __name__ == "__main__":
    main()
