#!/usr/bin/env python3
"""Generate figures from completed summary files; missing data is an error."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

PHASE = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=PHASE / "summaries" / "summary.csv")
    parser.add_argument("--output", type=Path, default=PHASE / "figures" / "phase11_summary.png")
    args = parser.parse_args()
    if not args.summary.exists():
        raise SystemExit(f"missing completed summary: {args.summary}")
    with args.summary.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit("summary has no completed records")
    labels = [f"{row['stage']}\n{row['variant']}\n{row['task']}" for row in rows]
    values = [float(row["mean"]) * 100 for row in rows]
    errors = [float(row["std_ddof1"]) * 100 for row in rows]
    fig, ax = plt.subplots(figsize=(10, 5), dpi=220)
    ax.errorbar(range(len(values)), values, yerr=errors, fmt="o", capsize=3, color="#1f5aa6")
    ax.set_xticks(range(len(values)), labels, rotation=45, ha="right")
    ax.set_ylabel("指标（%）")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=600, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {args.output} and PDF")


if __name__ == "__main__":
    main()
