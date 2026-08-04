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

SEEDS = (42, 43, 44, 45, 46)
TASKS = ("binary", "multiclass")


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


def _is_complete(
    metrics_path: Path,
    *,
    task: str,
    seed: int,
    expected_profile: str,
) -> bool:
    if not metrics_path.exists():
        return False
    try:
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if payload.get("task") != task or int(payload.get("seed", -1)) != seed:
        return False
    if len(payload.get("conditions", {})) != 21:
        return False
    source_run = Path(str(payload.get("source_run", "")))
    config_path = source_run / "run_config.json"
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return str(config.get("run_profile", "")) == expected_profile


def _run_one(
    *,
    runs: Path,
    output_dir: Path,
    task: str,
    seed: int,
    profile: str,
    protocol: Path,
    eval_split: str,
    fold: int | None,
) -> None:
    output = output_dir / task
    if fold is not None:
        output = output / f"fold_{fold}"
    output = output / f"seed_{seed}"
    metrics_path = output / "robustness_metrics.json"
    if _is_complete(metrics_path, task=task, seed=seed, expected_profile=profile):
        location = f" fold={fold}" if fold is not None else ""
        print(f"robustness complete; skipped: task={task}{location} seed={seed}")
        return
    source = find_run(runs, task, seed, profile)
    location = f" fold={fold}" if fold is not None else ""
    print(f"robustness: task={task}{location} seed={seed} source={source.name}")
    run_robustness_suite(source, protocol, eval_split, output)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=PHASE / "runs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PHASE / "generated" / "robustness",
    )
    parser.add_argument("--scope", choices=("participating", "strict"), default="participating")
    parser.add_argument("--run-profile", default="phase10_participating_v1")
    args = parser.parse_args()
    if args.scope == "participating":
        protocol = WORKSPACE / "data" / "protocol_dev_v2_fallpos"
        for task in TASKS:
            for seed in SEEDS:
                _run_one(
                    runs=args.runs,
                    output_dir=args.output_dir,
                    task=task,
                    seed=seed,
                    profile=args.run_profile,
                    protocol=protocol,
                    eval_split="val",
                    fold=None,
                )
        return

    for fold in range(5):
        protocol = WORKSPACE / "data" / f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
        profile = f"phase10_adam_aligned_subject_heldout_strict_v1_f{fold}"
        for task in TASKS:
            for seed in SEEDS:
                _run_one(
                    runs=args.runs,
                    output_dir=args.output_dir,
                    task=task,
                    seed=seed,
                    profile=profile,
                    protocol=protocol,
                    eval_split="test",
                    fold=fold,
                )


if __name__ == "__main__":
    main()
