"""A4-I-L-MD-robust vs A1L-I-MD-robust 缺失评估对比。"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A1L_DIR = ROOT / "experiments" / "phase3_video_missing_md_robust" / "results"
RATES = [0.0, 0.2, 0.5, 1.0]


def load_rows(d: Path, variant: str) -> list[dict]:
    if not d.exists():
        return []
    return [json.loads(p.read_text()) for p in d.glob("*.json") if variant in p.name]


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--a4-phase",
        default="phase3_video_missing_a4il_md_robust",
        help="A4 缺失评估结果目录名（experiments/<name>/results）",
    )
    args = parser.parse_args()
    a4_dir = ROOT / "experiments" / args.a4_phase / "results"

    a1 = load_rows(A1L_DIR, "A1LIMD")
    a4 = load_rows(a4_dir, "A4ILMD")
    print(f"# A4-I-L-MD vs A1L-I-MD（FedAvg，robust checkpoint）\n")
    print(f"A4 结果目录: {args.a4_phase}\n")
    if not a4:
        print("尚无 A4ILMD 评估结果。请先完成训练与评估。")
    print("| 缺失率 | A1L-I-MD overall | A4-I-L-MD overall | Δ | A1L q对比 |")
    print("| ---: | ---: | ---: | ---: | --- |")
    for rate in RATES:
        v1 = agg(a1, "fedavg", "A1LIMD", rate, "overall_accuracy")
        v4 = agg(a4, "fedavg", "A4ILMD", rate, "overall_accuracy")
        d = "-"
        if v1 and v4 and len(v1) == len(v4):
            d = f"{st.mean(v4)-st.mean(v1):+.2f}"
        elif v1 and v4:
            d = f"{st.mean(v4)-st.mean(v1):+.2f}"
        print(f"| {rate:.0%} | {fmt(v1)} | {fmt(v4)} | {d} | |")

    if a4:
        print("\n**100% 缺失 overall**：")
        print(f"- A1L-I-MD: {fmt(agg(a1,'fedavg','A1LIMD',1.0,'overall_accuracy'))}")
        print(f"- A4-I-L-MD: {fmt(agg(a4,'fedavg','A4ILMD',1.0,'overall_accuracy'))}")
        print(f"- IMU-only-L 基线: 77.03±0.35（来自先前实验）")


if __name__ == "__main__":
    main()
