#!/usr/bin/env python3
"""Aggregate completed robustness evaluations without filling missing runs."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


PHASE = Path(__file__).resolve().parents[1]
METRICS = ("accuracy", "macro_f1", "fall_recall", "specificity", "fall_f1")
RETENTION = (
    "accuracy_retention_percent",
    "accuracy_drop_points",
    "macro_f1_retention_percent",
    "macro_f1_drop_points",
    "fall_recall_retention_percent",
    "fall_recall_drop_points",
)


def _source_metadata(payload: dict) -> tuple[str, int | None]:
    profile = str(payload.get("run_profile", ""))
    if not profile:
        source = Path(str(payload.get("source_run", "")))
        try:
            config = json.loads((source / "run_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"cannot read source run config for {source}") from exc
        profile = str(config.get("run_profile", ""))
    if profile == "phase10_adam_aligned_participating_v1":
        return "participating", None
    match = re.fullmatch(r"phase10_adam_aligned_subject_heldout_strict_v1_f(\d+)", profile)
    if match:
        return "strict", int(match.group(1))
    raise ValueError(f"unsupported robustness source profile: {profile}")


def collect(root: Path) -> tuple[list[dict], set[tuple]]:
    rows: list[dict] = []
    runs: set[tuple] = set()
    for metrics_path in sorted(root.rglob("robustness_metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        conditions = payload.get("conditions", {})
        if len(conditions) != 21:
            raise RuntimeError(f"incomplete condition set ({len(conditions)}): {metrics_path}")
        scope, fold = _source_metadata(payload)
        task = str(payload["task"])
        seed = int(payload["seed"])
        identity = (scope, task, fold, seed)
        if identity in runs:
            raise RuntimeError(f"duplicate robustness run identity: {identity}")
        runs.add(identity)
        for condition, values in sorted(conditions.items()):
            metrics = values.get("metrics", {})
            retention = values.get("retention", {})
            row = {
                "scope": scope,
                "task": task,
                "fold": fold,
                "seed": seed,
                "condition": condition,
                "source_run": payload["source_run"],
            }
            row.update({key: metrics.get(key) for key in METRICS})
            row.update({key: retention.get(key) for key in RETENTION})
            rows.append(row)
    return rows, runs


def summarize(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[(row["scope"], row["task"], row["condition"])].append(row)
    summaries = []
    for (scope, task, condition), group in sorted(grouped.items()):
        summary = {
            "scope": scope,
            "task": task,
            "condition": condition,
            "runs": len(group),
        }
        for metric in (*METRICS, *RETENTION):
            values = np.asarray(
                [float(row[metric]) for row in group if row.get(metric) is not None],
                dtype=float,
            )
            summary[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            summary[f"{metric}_std"] = (
                float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) else None)
            )
        summaries.append(summary)
    return summaries


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"no rows for {path.name}")
    fieldnames = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _expected(scope: str) -> int:
    return {"participating": 10, "strict": 50}[scope]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scope", choices=("participating", "strict"), required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    rows, runs = collect(args.input_root)
    wrong_scope = sorted(identity for identity in runs if identity[0] != args.scope)
    if wrong_scope:
        raise RuntimeError(f"unexpected scope under {args.input_root}: {wrong_scope[:3]}")
    if args.require_complete and len(runs) != _expected(args.scope):
        raise RuntimeError(
            f"incomplete robustness evaluations: found={len(runs)} "
            f"expected={_expected(args.scope)} scope={args.scope}"
        )
    summaries = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "robustness_per_run.csv", rows)
    _write_csv(args.output_dir / "robustness_summary.csv", summaries)
    (args.output_dir / "robustness_summary.json").write_text(
        json.dumps(
            {
                "input_root": str(args.input_root),
                "scope": args.scope,
                "completed_runs": len(runs),
                "expected_runs": _expected(args.scope),
                "groups": summaries,
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"robustness aggregation complete: scope={args.scope} runs={len(runs)}")


if __name__ == "__main__":
    main()
