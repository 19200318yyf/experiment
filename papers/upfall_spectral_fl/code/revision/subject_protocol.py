"""Manifest construction and integrity checks for subject-held-out folds."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


EVENT_KEY_FIELDS = ("subject", "activity", "trial")


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
    return rows


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def unique_events(*collections: Iterable[dict]) -> list[dict]:
    unique: dict[tuple[int, int, int], dict] = {}
    for rows in collections:
        for row in rows:
            key = tuple(int(row[field]) for field in EVENT_KEY_FIELDS)
            candidate = dict(row)
            candidate["event_id"] = candidate.get(
                "event_id", f"S{key[0]:02d}_A{key[1]:02d}_T{key[2]}"
            )
            if key in unique:
                left = {k: v for k, v in unique[key].items() if k != "split"}
                right = {k: v for k, v in candidate.items() if k != "split"}
                if left != right:
                    raise ValueError(f"conflicting metadata for event {key}")
            unique[key] = candidate
    return [unique[key] for key in sorted(unique)]


def build_strict_fold(events: Iterable[dict], train_subjects: set[int], test_subjects: set[int]) -> list[dict]:
    if train_subjects & test_subjects:
        raise ValueError("training and test subjects overlap")
    rows: list[dict] = []
    for source in events:
        subject = int(source["subject"])
        if subject in train_subjects:
            split = "train"
        elif subject in test_subjects:
            split = "test"
        else:
            continue
        row = dict(source)
        row["split"] = split
        rows.append(row)
    validate_subject_disjoint(rows)
    return sorted(rows, key=lambda r: (r["split"], int(r["subject"]), int(r["activity"]), int(r["trial"])))


def validate_subject_disjoint(rows: Iterable[dict]) -> dict:
    train_subjects = {int(row["subject"]) for row in rows if row.get("split") == "train"}
    test_subjects = {int(row["subject"]) for row in rows if row.get("split") == "test"}
    overlap = train_subjects & test_subjects
    if overlap:
        raise AssertionError(f"subject leakage: {sorted(overlap)}")
    if not train_subjects or not test_subjects:
        raise AssertionError("strict fold requires non-empty train and test subjects")
    return {
        "train_subjects": sorted(train_subjects),
        "test_subjects": sorted(test_subjects),
        "n_train_subjects": len(train_subjects),
        "n_test_subjects": len(test_subjects),
    }

