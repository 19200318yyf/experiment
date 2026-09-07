"""汇总基线 + Modality Dropout 视频缺失评估。"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE_DIR = ROOT / "experiments" / "phase3_video_missing" / "results"
MD_FULL_DIR = ROOT / "experiments" / "phase3_video_missing_md_full" / "results"
MD_ROBUST_DIR = ROOT / "experiments" / "phase3_video_missing_md_robust" / "results"

LABELS = {
    "IMUL": "IMU-only-L",
    "A0L": "Late-Concat-L",
    "A1LI": "A1L-I",
    "A0LMD": "A0L-MD",
    "A1LIMD": "A1L-I-MD",
}
ORDER_BASE = ["IMUL", "A0L", "A1LI"]
ORDER_MD = ["A0LMD", "A1LIMD"]
RATES = [0.0, 0.2, 0.5, 1.0]


def load_dir(d: Path) -> list[dict]:
    if not d.exists():
        return []
    return [json.loads(p.read_text()) for p in d.glob("*.json")]


def agg(rows: list[dict], algo: str, variant: str, rate: float, metric: str) -> list[float]:
    out = []
    for r in rows:
        if r.get("algorithm") != algo or r.get("variant") != variant:
            continue
        if abs(r.get("missing_rate", -1) - rate) > 1e-6:
            continue
        v = r.get(metric)
        if v is not None:
            out.append(float(v))
    return out


def fmt(vals: list[float]) -> str:
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{st.mean(vals):.2f}±{st.stdev(vals):.2f}"


def print_table(title: str, rows: list[dict], algo: str, variants: list[str], metric: str):
    print(f"### {title}\n")
    print("| 缺失率 | " + " | ".join(LABELS[v] for v in variants) + " |")
    print("| ---: | " + " | ".join(["---:"] * len(variants)) + " |")
    for rate in RATES:
        cells = [fmt(agg(rows, algo, v, rate, metric)) for v in variants]
        print(f"| {rate:.0%} | " + " | ".join(cells) + " |")
    print()


def main():
    baseline = load_dir(BASELINE_DIR)
    md_full = load_dir(MD_FULL_DIR)
    md_robust = load_dir(MD_ROBUST_DIR)

    print("# 视频缺失评估汇总\n")
    print(f"基线 {len(baseline)} 条，MD-full {len(md_full)} 条，MD-robust {len(md_robust)} 条\n")

    for algo in ("centralized", "fedavg"):
        print(f"## {algo.upper()}\n")
        print_table("基线 overall_accuracy", baseline, algo, ORDER_BASE, "overall_accuracy")
        print_table("基线 missing_accuracy（仅缺失子集）", baseline, algo, ORDER_BASE, "missing_accuracy")
        if md_full:
            print_table("A0LMD/A1LIMD-MD-full overall", md_full, algo, ORDER_MD, "overall_accuracy")
            print_table("A0LMD/A1LIMD-MD-full missing", md_full, algo, ORDER_MD, "missing_accuracy")
        if md_robust:
            print_table("A0LMD/A1LIMD-MD-robust overall", md_robust, algo, ORDER_MD, "overall_accuracy")
            print_table("A0LMD/A1LIMD-MD-robust missing", md_robust, algo, ORDER_MD, "missing_accuracy")

    # FedAvg 100% 判定
    print("## 判定（FedAvg，100%缺失 overall）\n")
    for name, rows, variants in [
        ("基线", baseline, ["IMUL", "A0L", "A1LI"]),
        ("MD-full", md_full, ORDER_MD),
        ("MD-robust", md_robust, ORDER_MD),
    ]:
        if not rows:
            continue
        parts = [f"{LABELS[v]}={fmt(agg(rows,'fedavg',v,1.0,'overall_accuracy'))}" for v in variants]
        print(f"- {name}: {', '.join(parts)}")


if __name__ == "__main__":
    main()
