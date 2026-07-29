#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--fold", type=int, required=True)
    args = parser.parse_args()
    for config_path in args.runs.glob("*/run_config.json"):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            result = json.loads((config_path.parent / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        metrics = result.get("test_metrics", {})
        if (
            config.get("method") == "fedper"
            and config.get("eval_protocol") == "heldout_b1"
            and config.get("task") == args.task
            and int(config.get("seed", -1)) == args.seed
            and int(config.get("fold", -1)) == args.fold
            and int(metrics.get("n", 0)) > 0
        ):
            print(config_path.parent)
            return
    raise SystemExit(1)


if __name__ == "__main__":
    main()

