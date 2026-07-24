"""汇总视频缺失评估：按缺失率报告 overall / missing / available 指标。"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "experiments" / "phase3_video_missing" / "results"

LABELS = {
    "IMUL": "IMU-only-L",
    "VIDEOL": "Video-only-L",
    "A0L": "Late-Concat-L",
    "A1L": "A1L-V",
    "A1LI": "A1L-I",
}
ORDER = ["IMUL", "VIDEOL", "A0L", "A1L", "A1LI"]
ALGOS = ("centralized", "fedavg")
TRAIN_SEEDS = [42, 43, 44]
MISSING_RATES = [0.0, 0.2, 0.5, 1.0]


def load_all() -> list[dict]:
    rows = []
    if not RESULTS_DIR.exists():
        return rows
    for p in RESULTS_DIR.glob("*.json"):
        rows.append(json.loads(p.read_text(encoding="utf-8")))
    return rows


def fmt(vals: list[float]) -> str:
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{st.mean(vals):.2f}±{st.stdev(vals):.2f}"


def aggregate(rows: list[dict], algo: str, rate: float, metric: str) -> dict[str, list[float]]:
    """对 train_seed × mask_seed 聚合。"""
    out: dict[str, list[float]] = {v: [] for v in ORDER}
    for r in rows:
        if r["algorithm"] != algo or abs(r["missing_rate"] - rate) > 1e-6:
            continue
        v = r["variant"]
        val = r.get(metric)
        if val is not None and v in out:
            out[v].append(float(val))
    return out


def main():
    rows = load_all()
    if not rows:
        print("尚无评估结果。请先运行 run_video_missing_eval.py")
        return

    print(f"已加载 {len(rows)} 条评估结果\n")

    for algo in ALGOS:
        print(f"## {algo.upper()} — missing_accuracy（视频缺失子集）\n")
        print("| 缺失率 | " + " | ".join(LABELS[v] for v in ORDER) + " |")
        print("| ---: | " + " | ".join(["---:"] * len(ORDER)) + " |")
        for rate in MISSING_RATES:
            agg = aggregate(rows, algo, rate, "missing_accuracy")
            cells = [fmt(agg[v]) for v in ORDER]
            print(f"| {rate:.0%} | " + " | ".join(cells) + " |")
        print()

        print(f"## {algo.upper()} — overall_accuracy\n")
        print("| 缺失率 | " + " | ".join(LABELS[v] for v in ORDER) + " |")
        print("| ---: | " + " | ".join(["---:"] * len(ORDER)) + " |")
        for rate in MISSING_RATES:
            agg = aggregate(rows, algo, rate, "overall_accuracy")
            cells = [fmt(agg[v]) for v in ORDER]
            print(f"| {rate:.0%} | " + " | ".join(cells) + " |")
        print()

    # FedAvg 判定辅助：100%缺失 vs IMUL
    print("## 判定辅助（FedAvg，100%缺失 missing_accuracy vs IMU-only-L）\n")
    for rate in [1.0]:
        imu = aggregate(rows, "fedavg", rate, "missing_accuracy")["IMUL"]
        a0 = aggregate(rows, "fedavg", rate, "missing_accuracy")["A0L"]
        a1v = aggregate(rows, "fedavg", rate, "missing_accuracy")["A1L"]
        a1i = aggregate(rows, "fedavg", rate, "missing_accuracy")["A1LI"]
        print(f"- IMU-only-L:     {fmt(imu)}")
        print(f"- Late-Concat-L:  {fmt(a0)}")
        print(f"- A1L-V:          {fmt(a1v)}")
        print(f"- A1L-I:          {fmt(a1i)}")
        if imu and a1i:
            print(f"- A1L-I 与 IMUL 差距（missing_acc）: {st.mean(a1i)-st.mean(imu):+.2f}%（均值）")


if __name__ == "__main__":
    main()
