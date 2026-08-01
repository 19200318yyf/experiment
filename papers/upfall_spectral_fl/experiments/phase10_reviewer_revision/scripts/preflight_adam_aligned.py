#!/usr/bin/env python3
"""Validate the Adam-aligned queues and required prepared data."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from revision.subject_protocol import load_jsonl, validate_subject_disjoint


EXPECTED_COUNTS = {
    "01_participating.tsv": 60,
    "02_subject_heldout.tsv": 200,
    "03_spectral_sensitivity.tsv": 40,
}


def queue_rows(path: Path) -> list[tuple[str, ...]]:
    rows: list[tuple[str, ...]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 13:
                raise AssertionError(f"{path}:{line_number} has {len(row)} fields, expected 13")
            if row[11] != "adam" or float(row[12]) != 0.001:
                raise AssertionError(f"{path}:{line_number} is not Adam at learning rate 0.001")
            if row[0] == "scaffold":
                raise AssertionError(f"{path}:{line_number} must not run SCAFFOLD with Adam")
            rows.append(tuple(row))
    return rows


def require_nonempty(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-data", action="store_true")
    args = parser.parse_args()

    total = 0
    for name, expected in EXPECTED_COUNTS.items():
        path = PHASE / "jobs_adam_aligned" / name
        rows = queue_rows(path)
        if len(rows) != expected:
            raise AssertionError(f"{name}: expected {expected}, found {len(rows)}")
        if len(rows) != len(set(rows)):
            raise AssertionError(f"duplicate jobs in {name}")
        total += len(rows)
        print(f"queue ok: {name} ({len(rows)})")

    flfd_rows: list[tuple[str, ...]] = []
    flfd_path = PHASE / "jobs_adam_aligned" / "04_flfd_metrics.tsv"
    with flfd_path.open(encoding="utf-8", newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle, delimiter="\t"), start=1):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 2 or row[0] not in ("binary", "multiclass"):
                raise AssertionError(f"{flfd_path}:{line_number} must contain task and seed")
            flfd_rows.append(tuple(row))
    if len(flfd_rows) != 10 or len(flfd_rows) != len(set(flfd_rows)):
        raise AssertionError("04_flfd_metrics.tsv must contain 10 unique jobs")
    total += len(flfd_rows)
    print("queue ok: 04_flfd_metrics.tsv (10)")

    for fold in range(5):
        manifest = WORKSPACE / "manifest" / f"events_subject_heldout_strict_fold{fold}_v1.jsonl"
        summary = validate_subject_disjoint(load_jsonl(manifest))
        if summary["n_train_subjects"] != 12 or summary["n_test_subjects"] != 3:
            raise AssertionError(f"unexpected strict fold sizes: fold={fold} {summary}")
        if args.require_data:
            protocol = WORKSPACE / "data" / f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos" / "proposed"
            require_nonempty(protocol / "train.pkl")
            require_nonempty(protocol / "test.pkl")

    if args.require_data:
        protocol = WORKSPACE / "data" / "protocol_dev_v2_fallpos" / "proposed"
        require_nonempty(protocol / "train.pkl")
        require_nonempty(protocol / "val.pkl")
        flfd = WORKSPACE / "data" / "protocol_dev_v2_fallpos" / "flfd" / "TS+C1"
        require_nonempty(flfd / "train.pkl")
        require_nonempty(flfd / "val.pkl")

    print(f"Adam-aligned preflight ok: {total} new training jobs")


if __name__ == "__main__":
    main()
