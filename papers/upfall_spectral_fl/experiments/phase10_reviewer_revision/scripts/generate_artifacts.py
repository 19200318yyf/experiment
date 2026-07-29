#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
for path in (CODE / "tools",):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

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
            and config.get("run_profile") == "phase10_participating_v1"
        ):
            continue
        predictions = config_path.parent / "val_predictions.json"
        if predictions.exists():
            seed = int(config["seed"])
            current = found.get(seed)
            if current is None or predictions.stat().st_mtime > current.stat().st_mtime:
                found[seed] = predictions
    missing = sorted(set((42, 43, 44, 45, 46)) - set(found))
    if missing:
        raise FileNotFoundError(f"missing proposed multiclass predictions for seeds: {missing}")
    return [found[seed] for seed in sorted(found)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=PHASE / "runs")
    parser.add_argument("--output-dir", type=Path, default=PHASE / "generated" / "figures")
    args = parser.parse_args()
    subprocess.run(
        [
            sys.executable,
            str(PHASE / "scripts" / "aggregate_results.py"),
            "--runs",
            str(args.runs),
            "--output-dir",
            str(PHASE / "generated" / "summaries"),
            "--require-complete",
        ],
        check=True,
    )
    prediction_files = find_prediction_files(args.runs)
    y_true, y_pred = load_predictions(prediction_files)
    render(normalized_confusion(y_true, y_pred), args.output_dir / "multiclass_confusion_matrix_zh")
    subprocess.run(
        [
            sys.executable,
            str(PHASE / "scripts" / "plot_phase10_results.py"),
            "--runs",
            str(args.runs),
            "--output-dir",
            str(args.output_dir),
        ],
        check=True,
    )
    print(f"confusion matrix generated from {len(prediction_files)} seeds")


if __name__ == "__main__":
    main()
