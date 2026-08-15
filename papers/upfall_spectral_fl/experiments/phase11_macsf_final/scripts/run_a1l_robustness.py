#!/usr/bin/env python3
"""Inference-only E6 for Phase10 FedAvg-A1L checkpoints. Does not retrain."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
P10 = REPO / "papers" / "upfall_spectral_fl" / "experiments" / "phase10_reviewer_revision" / "runs_adam_aligned"
EVALUATOR = Path(__file__).resolve().with_name("evaluate_robustness.py")


def is_target(config: dict, include_participating: bool) -> bool:
    if config.get("method") != "fedavg" or config.get("variant") != "A1L":
        return False
    if config.get("optimizer") != "adam" or float(config.get("learning_rate", -1)) != 0.001:
        return False
    profile = str(config.get("run_profile", ""))
    if "subject_heldout_strict" in profile:
        return True
    return include_participating and profile.endswith("participating_v1")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-participating", action="store_true")
    args = parser.parse_args()
    candidates = []
    for config_path in sorted(P10.glob("*/run_config.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        run_dir = config_path.parent
        if not is_target(config, args.include_participating):
            continue
        if not (run_dir / "result.json").exists() or not (run_dir / "model.pt").exists():
            raise SystemExit(f"incomplete A1L run: {run_dir}")
        candidates.append((run_dir, config))
    if not candidates:
        raise SystemExit("no Phase10 Adam-aligned FedAvg-A1L checkpoints found")
    output_root = PHASE / "summaries" / "robustness_a1l"
    output_root.mkdir(parents=True, exist_ok=True)
    for run_dir, config in candidates:
        target = output_root / run_dir.name
        if (target / "robustness_metrics.json").exists():
            continue
        command = [
            sys.executable, str(EVALUATOR),
            "--run-dir", str(run_dir),
            "--protocol-dir", str(config["protocol_dir"]),
            "--eval-split", str(config["eval_split"]),
            "--output-dir", str(target),
        ]
        print(f"A1L E6 {run_dir.name}", flush=True)
        subprocess.run(command, cwd=REPO, check=True)
    print(f"A1L robustness complete for {len(candidates)} runs")


if __name__ == "__main__":
    main()
