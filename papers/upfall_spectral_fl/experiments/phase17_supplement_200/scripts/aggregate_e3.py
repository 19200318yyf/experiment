#!/usr/bin/env python3
"""Aggregate Phase17 E3 frequency-sensitivity runs into analysis/E3_sensitivity_summary.json."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
CONFIG_ORDER = (
    "default", "segments1", "segments2", "segments8",
    "fft16", "fft32", "hann", "hamming", "dropdc",
)
LABEL = {
    "default": "默认 P=4, L=8, FFT-8, 矩形, 留 DC",
    "segments1": "P=1",
    "segments2": "P=2",
    "segments8": "P=8",
    "fft16": "FFT-16",
    "fft32": "FFT-32",
    "hann": "Hann",
    "hamming": "Hamming",
    "dropdc": "去 DC",
}


def mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    groups: dict[str, list[dict]] = defaultdict(list)
    for done_path in sorted((PHASE / "runs").glob("*/DONE.json")):
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        job_id = str(payload.get("job_id", ""))
        if payload.get("status") != "DONE" or not job_id.startswith("E3_"):
            continue
        result = json.loads((done_path.parent / "result.json").read_text(encoding="utf-8"))
        metrics = result.get("val_metrics") or {}
        config = job_id.split("_")[1]
        groups[config].append({
            "job_id": job_id,
            "seed": payload.get("seed"),
            "macro_f1": metrics.get("macro_f1"),
            "accuracy": metrics.get("accuracy"),
            "best_round": result.get("best_round"),
            "run_dir": str(done_path.parent),
        })
    summary = {"n_expected": 5, "configs": {}}
    for config in CONFIG_ORDER:
        rows = groups.get(config, [])
        f1s = [float(row["macro_f1"]) for row in rows if row["macro_f1"] is not None]
        accs = [float(row["accuracy"]) for row in rows if row["accuracy"] is not None]
        rounds = [float(row["best_round"]) for row in rows if row["best_round"] is not None]
        f1_mean, f1_std = mean_std(f1s)
        acc_mean, acc_std = mean_std(accs)
        round_mean, round_std = mean_std(rounds)
        summary["configs"][config] = {
            "label": LABEL[config],
            "n": len(rows),
            "complete": len(rows) == 5,
            "macro_f1_mean": f1_mean,
            "macro_f1_std": f1_std,
            "accuracy_mean": acc_mean,
            "accuracy_std": acc_std,
            "best_round_mean": round_mean,
            "best_round_std": round_std,
            "runs": rows,
        }
    out = PHASE / "analysis" / "E3_sensitivity_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    for config in CONFIG_ORDER:
        item = summary["configs"][config]
        if item["n"] == 0:
            print(f"{config:12s} 0/5")
            continue
        print(
            f"{config:12s} {item['n']}/5  "
            f"F1={item['macro_f1_mean']:.2f} ± {item['macro_f1_std']:.2f}  "
            f"Acc={item['accuracy_mean']:.2f} ± {item['accuracy_std']:.2f}"
        )


if __name__ == "__main__":
    main()
