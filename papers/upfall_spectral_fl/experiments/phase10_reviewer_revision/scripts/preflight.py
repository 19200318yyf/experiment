#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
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
    "01_participating.tsv": 70,
    "02_subject_heldout.tsv": 250,
    "03_spectral_sensitivity.tsv": 40,
}


def queue_rows(path: Path) -> list[tuple[str, ...]]:
    rows = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 11:
                raise AssertionError(f"{path}:{len(rows) + 1} has {len(row)} fields, expected 11")
            rows.append(tuple(row))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-data", action="store_true")
    args = parser.parse_args()
    all_jobs = []
    for name, expected in EXPECTED_COUNTS.items():
        path = PHASE / "jobs" / name
        rows = queue_rows(path)
        if len(rows) != expected:
            raise AssertionError(f"{name}: expected {expected}, found {len(rows)}")
        if len(rows) != len(set(rows)):
            raise AssertionError(f"duplicate jobs in {name}")
        all_jobs.extend(rows)
        print(f"queue ok: {name} ({len(rows)})")

    personalization_path = PHASE / "jobs" / "04_personalization.tsv"
    personalization_rows = []
    with personalization_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 5:
                raise AssertionError("personalization queue rows must have five fields")
            personalization_rows.append(tuple(row))
    if len(personalization_rows) != 25 or len(personalization_rows) != len(set(personalization_rows)):
        raise AssertionError("personalization queue must contain 25 unique jobs")
    print("queue ok: 04_personalization.tsv (25)")

    adapted_path = PHASE / "jobs" / "05_adapted_baselines.tsv"
    adapted_rows = []
    with adapted_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if not row or row[0].startswith("#"):
                continue
            if len(row) != 3:
                raise AssertionError("adapted-baseline queue rows must have three fields")
            adapted_rows.append(tuple(row))
    if len(adapted_rows) != 20 or len(adapted_rows) != len(set(adapted_rows)):
        raise AssertionError("adapted-baseline queue must contain 20 unique jobs")
    print("queue ok: 05_adapted_baselines.tsv (20)")

    manifest_dir = WORKSPACE / "manifest"
    for fold in range(5):
        rows = load_jsonl(manifest_dir / f"events_subject_heldout_strict_fold{fold}_v1.jsonl")
        summary = validate_subject_disjoint(rows)
        if summary["n_train_subjects"] != 12 or summary["n_test_subjects"] != 3:
            raise AssertionError(f"unexpected fold sizes: fold={fold} {summary}")
        if args.require_data:
            data = WORKSPACE / "data" / f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos" / "proposed"
            for split in ("train", "test"):
                path = data / f"{split}.pkl"
                if not path.exists() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)
    if args.require_data:
        participating = WORKSPACE / "data" / "protocol_dev_v2_fallpos" / "proposed"
        for split in ("train", "val"):
            path = participating / f"{split}.pkl"
            if not path.exists() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
        for fold in range(5):
            personalized = WORKSPACE / "data" / f"protocol_heldout_b1_fold{fold}_v2_fallpos" / "proposed"
            for split in ("train", "adapt", "test"):
                path = personalized / f"{split}.pkl"
                if not path.exists() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)
        flfd = WORKSPACE / "data" / "protocol_dev_v2_fallpos" / "flfd" / "TS+C1"
        for split in ("train", "val"):
            path = flfd / f"{split}.pkl"
            if not path.exists() or path.stat().st_size == 0:
                raise FileNotFoundError(path)
        frontend = WORKSPACE / "experiments" / "phase5_baselines" / "checkpoints" / "tinycfl_frontend"
        for task in ("binary", "multiclass"):
            for modality in ("imu", "video"):
                path = frontend / f"{modality}_encoder_{task}_dev_s42.pt"
                if not path.exists() or path.stat().st_size == 0:
                    raise FileNotFoundError(path)
    total = len(all_jobs) + len(personalization_rows) + len(adapted_rows)
    print(f"preflight ok: {total} training jobs")


if __name__ == "__main__":
    main()
