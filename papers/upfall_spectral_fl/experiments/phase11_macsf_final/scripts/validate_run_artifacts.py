#!/usr/bin/env python3
"""Validate completed Phase11 run directories without recomputing metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]


def validate_run(path: Path) -> list[str]:
    errors: list[str] = []
    required = ("run_config.json", "result.json", "DONE.json")
    for name in required:
        if not (path / name).exists():
            errors.append(f"{path.name}: missing {name}")
    if errors:
        return errors
    try:
        done = json.loads((path / "DONE.json").read_text(encoding="utf-8"))
        result = json.loads((path / "result.json").read_text(encoding="utf-8"))
        config = json.loads((path / "run_config.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"{path.name}: invalid JSON: {exc}"]
    if done.get("status") != "DONE":
        errors.append(f"{path.name}: status is not DONE")
    if done.get("method_paper") != "MACSF":
        errors.append(f"{path.name}: paper method is not MACSF")
    if config.get("variant") not in {"A4PL", "A4PLU", "A4PLR"}:
        errors.append(f"{path.name}: unexpected internal variant")
    expected_round = int(config.get("rounds", 50))
    checkpoint_name = f"round{expected_round}_checkpoint.pt"
    if not (path / checkpoint_name).exists():
        errors.append(f"{path.name}: missing {checkpoint_name}")
    split = str(config.get("eval_split", "val"))
    prediction_file = path / f"{split}_predictions.json"
    if not prediction_file.exists():
        errors.append(f"{path.name}: missing {prediction_file.name}")
    else:
        try:
            predictions = json.loads(prediction_file.read_text(encoding="utf-8"))
            ids = [str(item["event_id"]) for item in predictions]
            if len(ids) != len(set(ids)):
                errors.append(f"{path.name}: duplicate stable event_id")
            if not ids:
                errors.append(f"{path.name}: empty predictions")
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            errors.append(f"{path.name}: invalid predictions: {exc}")
    if "A4L" in json.dumps(result, ensure_ascii=False):
        errors.append(f"{path.name}: A4L leaked into MACSF result artifact")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    run_dirs = sorted(path for path in (PHASE / "runs").iterdir() if path.is_dir()) if (PHASE / "runs").exists() else []
    errors = [error for path in run_dirs for error in validate_run(path)]
    if args.require_complete and not run_dirs:
        errors.append("no Phase11 run directories found")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"run artifacts ok: {len(run_dirs)} directories")


if __name__ == "__main__":
    main()
