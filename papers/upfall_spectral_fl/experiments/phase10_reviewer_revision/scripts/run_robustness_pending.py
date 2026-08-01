#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from revision.robustness_runner import run_robustness_suite


def find_run(runs: Path, task: str, seed: int, run_profile: str) -> Path:
    candidates = []
    for config_path in runs.glob("*/run_config.json"):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (
            config.get("method") == "fedavg"
            and config.get("variant") == "A4L"
            and config.get("task") == task
            and int(config.get("seed", -1)) == seed
            and config.get("run_profile") == run_profile
            and (config_path.parent / "result.json").exists()
            and ((config_path.parent / "model.pt").exists() or (config_path.parent / "best_model.pt").exists())
        ):
            candidates.append(config_path.parent)
    if not candidates:
        raise FileNotFoundError(f"no completed proposed run: task={task}, seed={seed}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=PHASE / "runs")
    parser.add_argument("--output-dir", type=Path, default=PHASE / "generated" / "robustness")
    parser.add_argument("--run-profile", default="phase10_participating_v1")
    args = parser.parse_args()
    protocol = WORKSPACE / "data" / "protocol_dev_v2_fallpos"
    for task in ("binary", "multiclass"):
        for seed in (42, 43, 44, 45, 46):
            output = args.output_dir / task / f"seed_{seed}"
            metrics_path = output / "robustness_metrics.json"
            if metrics_path.exists():
                try:
                    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
                    if len(payload.get("conditions", {})) == 21:
                        print(f"robustness complete; skipped: {task} seed={seed}")
                        continue
                except (OSError, ValueError):
                    pass
            source = find_run(args.runs, task, seed, args.run_profile)
            print(f"robustness: task={task} seed={seed} source={source.name}")
            run_robustness_suite(source, protocol, "val", output)


if __name__ == "__main__":
    main()
