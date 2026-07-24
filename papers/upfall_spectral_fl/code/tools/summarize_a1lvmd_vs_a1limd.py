"""A1L-V-MD-robust vs A1L-I-MD-robust 缺失评估对比。"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A1LI_DIR = ROOT / "experiments" / "phase3_video_missing_md_robust" / "results"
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
        "--a1lv-phase",
        default="phase3_video_missing_a1lv_md_robust",
        help="A1L-V-MD 缺失评估结果目录名（experiments/<name>/results）",
    )
    args = parser.parse_args()
    a1lv_dir = ROOT / "experiments" / args.a1lv_phase / "results"

    a1li = load_rows(A1LI_DIR, "A1LIMD")
    a1lv = load_rows(a1lv_dir, "A1LMD")
    print("# A1L-V-MD vs A1L-I-MD（FedAvg，robust checkpoint）\n")
    print(f"A1L-V-MD 结果目录: {args.a1lv_phase}\n")
    if not a1lv:
        print("尚无 A1LMD 评估结果。请先完成训练与评估。")
    print("| 缺失率 | A1L-V-MD overall | A1L-I-MD overall | Δ (V-I) |")
    print("| ---: | ---: | ---: | ---: |")
    for rate in RATES:
        vv = agg(a1lv, "fedavg", "A1LMD", rate, "overall_accuracy")
        vi = agg(a1li, "fedavg", "A1LIMD", rate, "overall_accuracy")
        d = "-"
        if vv and vi:
            d = f"{st.mean(vv) - st.mean(vi):+.2f}"
        print(f"| {rate:.0%} | {fmt(vv)} | {fmt(vi)} | {d} |")

    if a1lv:
        print("\n**100% 缺失 overall**：")
        print(f"- A1L-V-MD: {fmt(agg(a1lv, 'fedavg', 'A1LMD', 1.0, 'overall_accuracy'))}")
        print(f"- A1L-I-MD: {fmt(agg(a1li, 'fedavg', 'A1LIMD', 1.0, 'overall_accuracy'))}")
        print(f"- IMU-only-L 基线: 77.03±0.35（来自先前实验）")


if __name__ == "__main__":
    main()
