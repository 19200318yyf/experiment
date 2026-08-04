#!/usr/bin/env python3
"""Post-hoc fall-detection analysis from recorded binary predictions.

This script never trains a model and never estimates missing predictions.  It
recomputes the fixed operating-point metrics, evaluates a descriptive threshold
sweep, and summarizes strict-held-out performance per unseen subject.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from revision.clinical_metrics import compute_classification_metrics


SEEDS = (42, 43, 44, 45, 46)
DEFAULT_THRESHOLDS = tuple(index / 10.0 for index in range(1, 10))
REPORT_METRICS = (
    "accuracy",
    "fall_recall",
    "specificity",
    "ppv",
    "npv",
    "fall_f1",
    "fall_f2",
    "fnr",
    "fpr",
    "balanced_accuracy",
    "mcc",
    "auroc",
    "auprc",
    "false_alarms_per_100_nonfall_events",
    "missed_falls_per_100_fall_events",
)


def _scope_and_fold(profile: str) -> tuple[str, int | None] | None:
    if profile == "phase10_adam_aligned_participating_v1":
        return "participating", None
    match = re.fullmatch(r"phase10_adam_aligned_subject_heldout_strict_v1_f(\d+)", profile)
    if match:
        return "strict", int(match.group(1))
    return None


def discover_prediction_runs(runs: Path, scope: str) -> list[dict]:
    newest: dict[tuple[str, int | None, int], tuple[int, dict]] = {}
    for config_path in runs.rglob("run_config.json"):
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (
            config.get("method") == "fedavg"
            and config.get("variant") == "A4L"
            and config.get("task") == "binary"
            and config.get("optimizer") == "adam"
            and float(config.get("learning_rate", -1.0)) == 0.001
        ):
            continue
        parsed = _scope_and_fold(str(config.get("run_profile", "")))
        if parsed is None:
            continue
        run_scope, fold = parsed
        if scope != "all" and run_scope != scope:
            continue
        eval_split = "val" if run_scope == "participating" else "test"
        prediction_path = config_path.parent / f"{eval_split}_predictions.json"
        result_path = config_path.parent / "result.json"
        if not prediction_path.exists() or not result_path.exists():
            continue
        seed = int(config["seed"])
        identity = (run_scope, fold, seed)
        record = {
            "scope": run_scope,
            "fold": fold,
            "seed": seed,
            "profile": config["run_profile"],
            "run_dir": str(config_path.parent),
            "prediction_path": prediction_path,
        }
        modified = max(config_path.stat().st_mtime_ns, prediction_path.stat().st_mtime_ns)
        if identity not in newest or modified > newest[identity][0]:
            newest[identity] = (modified, record)
    return sorted(
        (item[1] for item in newest.values()),
        key=lambda row: (row["scope"], -1 if row["fold"] is None else row["fold"], row["seed"]),
    )


def _load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"empty prediction file: {path}")
    y_true = np.asarray([int(row["true_label"]) for row in rows], dtype=int)
    y_pred = np.asarray([int(row["pred_label"]) for row in rows], dtype=int)
    probabilities = np.asarray([row["probabilities"] for row in rows], dtype=float)
    clients = np.asarray([int(row["client_id"]) for row in rows], dtype=int)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError(f"binary probabilities must have shape [N,2]: {path}")
    if len(y_true) != len(y_pred) or len(y_true) != len(probabilities):
        raise ValueError(f"prediction length mismatch: {path}")
    if not np.isfinite(probabilities).all():
        raise ValueError(f"non-finite probability in {path}")
    return y_true, y_pred, probabilities, clients


def _fall_f2(metrics: dict) -> float | None:
    precision = metrics.get("ppv")
    recall = metrics.get("fall_recall")
    if precision is None or recall is None:
        return None
    precision = float(precision) / 100.0
    recall = float(recall) / 100.0
    denominator = 4.0 * precision + recall
    return 100.0 * (5.0 * precision * recall / denominator) if denominator else 0.0


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, probabilities: np.ndarray) -> dict:
    metrics = compute_classification_metrics(
        y_true,
        y_pred,
        probabilities,
        num_classes=2,
        positive_label=1,
    )
    metrics["fall_f2"] = _fall_f2(metrics)
    return metrics


def _flatten_metrics(prefix: dict, metrics: dict) -> dict:
    row = dict(prefix)
    row["n"] = int(metrics["n"])
    row.update({key: metrics.get(key) for key in REPORT_METRICS})
    return row


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def summarize(rows: list[dict], keys: tuple[str, ...]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(key) for key in keys)].append(row)
    summaries: list[dict] = []
    for identity, group in sorted(grouped.items(), key=lambda item: tuple(str(value) for value in item[0])):
        summary = {key: value for key, value in zip(keys, identity)}
        summary["runs"] = len(group)
        for metric in REPORT_METRICS:
            values = [float(row[metric]) for row in group if row.get(metric) is not None]
            mean, std = _mean_std(values)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
        summaries.append(summary)
    return summaries


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path.name}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_thresholds(raw: str) -> tuple[float, ...]:
    values = tuple(float(value.strip()) for value in raw.split(",") if value.strip())
    if not values or any(not 0.0 < value < 1.0 for value in values):
        raise ValueError("thresholds must be comma-separated values strictly between 0 and 1")
    if len(set(values)) != len(values):
        raise ValueError("thresholds must be unique")
    return tuple(sorted(values))


def expected_count(scope: str) -> int:
    return {"participating": 5, "strict": 25, "all": 30}[scope]


def main() -> None:
    parser = argparse.ArgumentParser(description="Fall-alarm operating point and subject analysis")
    parser.add_argument("--runs", type=Path, default=PHASE / "runs_adam_aligned")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PHASE / "generated_adam_aligned" / "supplemental" / "clinical",
    )
    parser.add_argument("--scope", choices=("participating", "strict", "all"), default="all")
    parser.add_argument(
        "--thresholds",
        default=",".join(f"{value:.1f}" for value in DEFAULT_THRESHOLDS),
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    thresholds = parse_thresholds(args.thresholds)
    discovered = discover_prediction_runs(args.runs, args.scope)
    if args.require_complete and len(discovered) != expected_count(args.scope):
        raise RuntimeError(
            f"incomplete binary prediction set: found={len(discovered)} "
            f"expected={expected_count(args.scope)} scope={args.scope}"
        )

    operating_rows: list[dict] = []
    threshold_rows: list[dict] = []
    subject_rows: list[dict] = []
    for record in discovered:
        y_true, y_pred, probabilities, clients = _load_predictions(record["prediction_path"])
        prefix = {key: record[key] for key in ("scope", "fold", "seed", "profile", "run_dir")}
        operating_rows.append(_flatten_metrics(prefix, _metrics(y_true, y_pred, probabilities)))

        positive_probability = probabilities[:, 1]
        for threshold in thresholds:
            threshold_pred = (positive_probability >= threshold).astype(int)
            threshold_rows.append(_flatten_metrics(
                {**prefix, "threshold": threshold},
                _metrics(y_true, threshold_pred, probabilities),
            ))

        for client_id in sorted(set(clients.tolist())):
            mask = clients == client_id
            client_metrics = _metrics(y_true[mask], y_pred[mask], probabilities[mask])
            subject_rows.append(_flatten_metrics(
                {**prefix, "client_id": int(client_id)},
                client_metrics,
            ))

    if not operating_rows:
        raise FileNotFoundError(f"no completed Adam-aligned binary predictions under {args.runs}")

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    operating_summary = summarize(operating_rows, ("scope",))
    threshold_summary = summarize(threshold_rows, ("scope", "threshold"))
    subject_summary = summarize(subject_rows, ("scope", "fold", "client_id"))
    _write_csv(output / "operating_point_per_run.csv", operating_rows)
    _write_csv(output / "operating_point_summary.csv", operating_summary)
    _write_csv(output / "threshold_sweep_per_run.csv", threshold_rows)
    _write_csv(output / "threshold_sweep_summary.csv", threshold_summary)
    _write_csv(output / "subject_metrics_per_run.csv", subject_rows)
    _write_csv(output / "subject_metrics_summary.csv", subject_summary)
    payload = {
        "source_runs": str(args.runs),
        "scope": args.scope,
        "positive_label": 1,
        "primary_operating_point": "recorded argmax predictions",
        "threshold_sweep_role": "descriptive sensitivity analysis; no test-set threshold selection",
        "thresholds": thresholds,
        "completed_prediction_runs": len(discovered),
        "operating_point_summary": operating_summary,
        "threshold_sweep_summary": threshold_summary,
        "subject_metrics_summary": subject_summary,
    }
    (output / "clinical_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"clinical analysis complete: runs={len(discovered)} "
        f"thresholds={len(thresholds)} subject_rows={len(subject_rows)}"
    )


if __name__ == "__main__":
    main()
