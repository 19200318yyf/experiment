"""Return success when a complete matching run already exists."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def protocol_tag(value: str) -> str:
    return {
        "participating": "participating_v2fp",
        "dev": "participating_v2fp",
        "final_v2": "final_v2fp",
    }.get(value, value)


def canonical_method(value: str) -> str:
    return "videol" if value.lower() == "viol" else value.lower()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()

    expected_protocol = protocol_tag(args.protocol)
    for config_path in sorted(args.runs.glob("*/run_config.json")):
        result_path = config_path.with_name("result.json")
        if not result_path.is_file():
            continue
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if (
            canonical_method(str(config.get("method", ""))) == canonical_method(args.method)
            and config.get("task") == args.task
            and int(config.get("seed", -1)) == args.seed
            and config.get("eval_protocol") == expected_protocol
            and config.get("run_profile") == args.profile
        ):
            metric_key = "test_metrics" if args.protocol == "final_v2" else "val_metrics"
            metrics = result.get(metric_key)
            if isinstance(metrics, dict) and "accuracy" in metrics:
                return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
