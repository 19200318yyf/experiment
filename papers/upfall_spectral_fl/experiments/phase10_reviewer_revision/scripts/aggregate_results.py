#!/usr/bin/env python3
"""Aggregate only completed Phase 10 runs; never synthesize missing values."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


PHASE = Path(__file__).resolve().parents[1]
METRICS = (
    "accuracy", "macro_precision", "macro_recall", "macro_f1", "fall_recall",
    "specificity", "ppv", "npv", "fall_f1", "fnr", "fpr",
    "balanced_accuracy", "mcc", "auroc", "auprc",
    "false_alarms_per_100_nonfall_events", "missed_falls_per_100_fall_events",
)
EXPECTED = {
    "participating": 70,
    "strict_heldout": 250,
    "spectral_sensitivity": 40,
    "personalization": 25,
    "adapted_baselines": 20,
}


def load_pair(config_path: Path) -> tuple[dict, dict] | None:
    result_path = config_path.parent / "result.json"
    try:
        return (
            json.loads(config_path.read_text(encoding="utf-8")),
            json.loads(result_path.read_text(encoding="utf-8")),
        )
    except (OSError, ValueError):
        return None


def metric_payload(config: dict, result: dict) -> dict | None:
    if "eval_split" in config:
        return result.get(f"{config['eval_split']}_metrics")
    if config.get("eval_protocol") == "heldout_b1":
        return result.get("test_metrics")
    if config.get("method") == "tinycfl_full":
        return result.get("val_metrics") or result.get("val_metrics_modality_mean")
    if config.get("phase") == "phase10_reviewer_revision":
        return result.get("val_metrics") or result.get("classification")
    return None


def classify(config: dict) -> tuple[str, str, str, str, int | None] | None:
    profile = str(config.get("run_profile", ""))
    task = str(config.get("task", ""))
    if profile in ("phase10_participating_v1", "phase10_adam_aligned_participating_v1"):
        method = str(config["method"])
        variant = str(config.get("variant", ""))
        return "participating", method, variant, task, None
    if profile.startswith((
        "phase10_subject_heldout_strict_v1_f",
        "phase10_adam_aligned_subject_heldout_strict_v1_f",
    )):
        fold = int(re.search(r"_f(\d+)$", profile).group(1))
        return "strict_heldout", str(config["method"]), str(config.get("variant", "")), task, fold
    if profile.startswith("phase10_sensitivity_"):
        setting = profile.removeprefix("phase10_sensitivity_")
        return "spectral_sensitivity", "fedavg", setting, task, None
    if profile.startswith("phase10_adam_aligned_sensitivity_") and profile.endswith("_v1"):
        setting = profile.removeprefix("phase10_adam_aligned_sensitivity_").removesuffix("_v1")
        return "spectral_sensitivity", "fedavg", setting, task, None
    if config.get("eval_protocol") == "heldout_b1" and config.get("method") == "fedper":
        return "personalization", "fedper", "head_only", task, int(config["fold"])
    if config.get("method") == "tinycfl_full":
        return "adapted_baselines", "tinycfl_adapted", "full", task, None
    if config.get("phase") == "phase10_reviewer_revision" and config.get("algorithm") == "fedavg":
        return "adapted_baselines", "flfd_adapted", "TS+C1", task, None
    return None


def normalized_metric(metrics: dict, key: str) -> float | None:
    aliases = {"macro_f1": ("macro_f1", "f1"), "auroc": ("auroc", "auc")}
    for candidate in aliases.get(key, (key,)):
        value = metrics.get(candidate)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            return float(value)
    return None


def collect(runs: Path) -> list[dict]:
    newest: dict[tuple, tuple[int, dict]] = {}
    for config_path in runs.rglob("run_config.json"):
        pair = load_pair(config_path)
        if pair is None:
            continue
        config, result = pair
        group = classify(config)
        metrics = metric_payload(config, result)
        if group is None or not isinstance(metrics, dict):
            continue
        n = int(metrics.get("n", 0))
        if n <= 0 and not any(key in metrics for key in ("accuracy", "macro_f1", "f1")):
            continue
        experiment, method, variant, task, fold = group
        seed = int(config["seed"])
        identity = (experiment, method, variant, task, fold, seed)
        record = {
            "experiment": experiment,
            "method": method,
            "variant": variant,
            "task": task,
            "fold": fold,
            "seed": seed,
            "n": n,
            "optimizer": config.get("optimizer"),
            "learning_rate": config.get("learning_rate"),
            "run_profile": config.get("run_profile"),
            "run_dir": str(config_path.parent),
        }
        record.update({key: normalized_metric(metrics, key) for key in METRICS})
        modified = config_path.stat().st_mtime_ns
        if identity not in newest or modified > newest[identity][0]:
            newest[identity] = (modified, record)
    return sorted((item[1] for item in newest.values()), key=lambda row: (
        row["experiment"], row["method"], row["variant"], row["task"],
        -1 if row["fold"] is None else row["fold"], row["seed"],
    ))


def summarize(records: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        grouped[(row["experiment"], row["method"], row["variant"], row["task"])].append(row)
    summaries = []
    for key, rows in sorted(grouped.items()):
        summary = {
            "experiment": key[0],
            "method": key[1],
            "variant": key[2],
            "task": key[3],
            "runs": len(rows),
            "seeds": sorted({row["seed"] for row in rows}),
            "folds": sorted({row["fold"] for row in rows if row["fold"] is not None}),
        }
        for metric in METRICS:
            values = np.asarray([row[metric] for row in rows if row[metric] is not None], dtype=float)
            summary[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            summary[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) else None)
        summaries.append(summary)
    return summaries


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("no completed results to write")
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=PHASE / "runs")
    parser.add_argument("--output-dir", type=Path, default=PHASE / "generated" / "summaries")
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    records = collect(args.runs)
    counts = {name: sum(row["experiment"] == name for row in records) for name in EXPECTED}
    missing = {name: expected - counts[name] for name, expected in EXPECTED.items() if counts[name] != expected}
    if args.require_complete and missing:
        raise RuntimeError(f"incomplete Phase 10 results: counts={counts}, expected={EXPECTED}")
    summaries = summarize(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "raw_results.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps({"counts": counts, "expected": EXPECTED, "groups": summaries}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if records:
        write_csv(args.output_dir / "raw_results.csv", records)
        write_csv(args.output_dir / "summary.csv", summaries)
    print(f"aggregated {len(records)} completed runs: {counts}")


if __name__ == "__main__":
    main()
