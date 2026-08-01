#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def metric_count(result: dict) -> int:
    candidates = (
        result.get("val_metrics"),
        result.get("val_metrics_modality_mean"),
        result.get("classification"),
    )
    for metrics in candidates:
        if isinstance(metrics, dict):
            if int(metrics.get("n", 0)) > 0:
                return int(metrics["n"])
            if any(key in metrics for key in ("accuracy", "f1", "macro_f1")):
                return 1
    return 0


def matches(config: dict, method: str, task: str, seed: int) -> bool:
    configured = str(config.get("method", ""))
    if method == "tinycfl_full":
        method_ok = configured == method
    else:
        method_ok = (
            config.get("algorithm") == "fedavg"
            and config.get("input_mode") == "TS+C1"
            and config.get("phase") == "phase10_reviewer_revision"
        )
    return method_ok and config.get("task") == task and int(config.get("seed", -1)) == seed


def has_required_metrics(result: dict, method: str, task: str) -> bool:
    if metric_count(result) <= 0:
        return False
    if method == "flfd_ts_c1" and task == "multiclass":
        metrics = result.get("classification")
        return isinstance(metrics, dict) and isinstance(metrics.get("macro_f1", metrics.get("f1")), (int, float))
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--method", choices=["tinycfl_full", "flfd_ts_c1"], required=True)
    parser.add_argument("--task", choices=["binary", "multiclass"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    for config_path in args.runs.rglob("run_config.json"):
        result_path = config_path.parent / "result.json"
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if matches(config, args.method, args.task, args.seed) and has_required_metrics(result, args.method, args.task):
            print(config_path.parent)
            return
    raise SystemExit(1)


if __name__ == "__main__":
    main()
