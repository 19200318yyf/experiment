#!/usr/bin/env python3
"""Generate final artifacts from Adam-aligned and explicitly reused results."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
if str(CODE / "tools") not in sys.path:
    sys.path.insert(0, str(CODE / "tools"))

from plot_confusion_matrix import load_predictions, normalized_confusion, render


def find_prediction_files(runs: Path) -> list[Path]:
    found: dict[int, Path] = {}
    for config_path in runs.glob("*/run_config.json"):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (
            config.get("method") == "fedavg"
            and config.get("variant") == "A4L"
            and config.get("task") == "multiclass"
            and config.get("run_profile") == "phase10_adam_aligned_participating_v1"
            and config.get("optimizer") == "adam"
            and float(config.get("learning_rate", -1.0)) == 0.001
        ):
            continue
        predictions = config_path.parent / "val_predictions.json"
        if predictions.exists():
            seed = int(config["seed"])
            current = found.get(seed)
            if current is None or predictions.stat().st_mtime_ns > current.stat().st_mtime_ns:
                found[seed] = predictions
    missing = sorted(set((42, 43, 44, 45, 46)) - set(found))
    if missing:
        raise FileNotFoundError(f"missing Adam-aligned multiclass predictions for seeds: {missing}")
    return [found[seed] for seed in sorted(found)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned-runs", type=Path, default=PHASE / "runs_adam_aligned")
    parser.add_argument("--legacy-runs", type=Path, default=PHASE / "runs")
    parser.add_argument("--output-root", type=Path, default=PHASE / "generated_adam_aligned")
    args = parser.parse_args()
    summary_dir = args.output_root / "summaries"
    figure_dir = args.output_root / "figures"
    robustness_dir = args.output_root / "robustness"

    subprocess.run(
        [
            sys.executable,
            str(PHASE / "scripts" / "aggregate_adam_aligned_results.py"),
            "--aligned-runs",
            str(args.aligned_runs),
            "--legacy-runs",
            str(args.legacy_runs),
            "--output-dir",
            str(summary_dir),
            "--require-complete",
        ],
        check=True,
    )

    prediction_files = find_prediction_files(args.aligned_runs)
    y_true, y_pred = load_predictions(prediction_files)
    render(normalized_confusion(y_true, y_pred), figure_dir / "多分类混淆矩阵")

    subprocess.run(
        [
            sys.executable,
            str(PHASE / "scripts" / "plot_phase10_results.py"),
            "--runs",
            str(args.aligned_runs),
            "--runs",
            str(args.legacy_runs),
            "--summary",
            str(summary_dir / "summary.json"),
            "--robustness",
            str(robustness_dir),
            "--output-dir",
            str(figure_dir),
        ],
        check=True,
    )
    print(f"Adam-aligned artifacts generated from {len(prediction_files)} seeds")


if __name__ == "__main__":
    main()
