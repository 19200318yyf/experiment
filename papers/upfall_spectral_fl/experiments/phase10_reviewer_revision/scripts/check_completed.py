#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


MATCH_FIELDS = (
    "method", "variant", "task", "seed", "protocol_dir", "eval_split", "run_profile",
    "spectral_num_segments", "spectral_fft_length", "spectral_window", "spectral_keep_dc",
)
OPTIONAL_MATCH_FIELDS = (
    "optimizer", "learning_rate", "rounds", "batch_size", "local_epochs",
    "clients_per_round", "fedprox_mu",
)


def normalize(config: dict) -> dict:
    normalized = dict(config)
    normalized["protocol_dir"] = Path(str(config["protocol_dir"])).name
    return normalized


def is_complete(run_dir: Path, expected: dict) -> bool:
    config_path = run_dir / "run_config.json"
    result_path = run_dir / "result.json"
    if not config_path.exists() or not result_path.exists():
        return False
    try:
        config = normalize(json.loads(config_path.read_text(encoding="utf-8")))
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return False
    if any(config.get(field) != expected.get(field) for field in MATCH_FIELDS):
        return False
    if any(
        expected.get(field) is not None and config.get(field) != expected[field]
        for field in OPTIONAL_MATCH_FIELDS
    ):
        return False
    metrics = result.get(f"{expected['eval_split']}_metrics")
    return isinstance(metrics, dict) and int(metrics.get("n", 0)) > 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    for field in MATCH_FIELDS:
        parser.add_argument(f"--{field.replace('_', '-')}", required=True)
    parser.add_argument("--optimizer", choices=("adam", "sgd"))
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--local-epochs", type=int)
    parser.add_argument("--clients-per-round", type=int)
    parser.add_argument("--fedprox-mu", type=float)
    args = parser.parse_args()
    expected = vars(args)
    expected["seed"] = int(expected["seed"])
    expected["spectral_num_segments"] = int(expected["spectral_num_segments"])
    expected["spectral_fft_length"] = None if expected["spectral_fft_length"] == "-" else int(expected["spectral_fft_length"])
    expected["spectral_keep_dc"] = expected["spectral_keep_dc"] == "1"
    expected["protocol_dir"] = Path(expected["protocol_dir"]).name
    if args.runs.exists():
        for run_dir in args.runs.iterdir():
            if run_dir.is_dir() and is_complete(run_dir, expected):
                print(run_dir)
                return
    raise SystemExit(1)


if __name__ == "__main__":
    main()
