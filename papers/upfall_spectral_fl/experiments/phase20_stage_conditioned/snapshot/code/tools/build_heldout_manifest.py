"""构建 held-out 协议 manifest（B0 零样本 / B1 个性化）。"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from constants import (
    ACTIVITIES,
    ALL_SUBJECTS,
    CAMERA_VIEW,
    DEV_TRAIN_TRIALS,
    DEV_VAL_TRIALS,
    FINAL_TEST_TRIALS,
    FINAL_TRAIN_TRIALS,
    SENSOR_SITE,
    TRIALS,
)
from fold_utils import get_fold_subjects, load_subject_folds
from paths import LABEL_SCHEMA_V2, MANIFEST_DIR, POSITIVE_LABEL_V2
from sensor_io import (
    binary_label_v2,
    build_camera_index,
    discover_available_events,
    event_id,
    load_sensor_dataframe,
    multiclass_label,
    norm_key,
    subject_to_client_id,
)


def _base_row(subject: int, activity: int, trial: str, split: str) -> dict:
    return {
        "event_id": event_id(subject, activity, trial),
        "subject": subject,
        "activity": activity,
        "trial": int(trial),
        "split": split,
        "client_id": subject_to_client_id(subject),
        "sensor_site": SENSOR_SITE,
        "camera": CAMERA_VIEW,
        "multiclass_label": multiclass_label(activity),
        "binary_label": binary_label_v2(activity),
        "binary_label_v2": binary_label_v2(activity),
        "label_schema": LABEL_SCHEMA_V2,
        "positive_label": POSITIVE_LABEL_V2,
    }


def assign_split_b0(trial: str, subject: int, train_subjects: set[int], test_subjects: set[int]) -> str | None:
    if subject in train_subjects:
        if trial in FINAL_TRAIN_TRIALS:
            return "train"
        return None
    if subject in test_subjects:
        if trial in FINAL_TEST_TRIALS:
            return "test"
        return None
    return None


def assign_split_b1(
    trial: str,
    subject: int,
    train_subjects: set[int],
    test_subjects: set[int],
) -> str | None:
    if subject in train_subjects:
        if trial in FINAL_TRAIN_TRIALS:
            return "train"
        return None
    if subject in test_subjects:
        if trial == "1":
            return "adapt"
        if trial == "2":
            return "val"
        if trial == "3":
            return "test"
        return None
    return None


def build_heldout_manifest(
    eval_protocol: str,
    fold: int,
    sensor_events: set,
    camera_index: dict,
) -> tuple[list[dict], dict]:
    train_list, test_list = get_fold_subjects(fold)
    train_subjects = set(train_list)
    test_subjects = set(test_list)

    assign_fn = assign_split_b0 if eval_protocol == "heldout_b0" else assign_split_b1
    rows: list[dict] = []

    for subject in sorted(train_subjects | test_subjects):
        for activity in ACTIVITIES:
            for trial in TRIALS:
                key = norm_key(subject, activity, trial)
                split = assign_fn(trial, subject, train_subjects, test_subjects)
                if split is None:
                    continue
                if key not in sensor_events:
                    continue
                if key not in camera_index or not camera_index[key]:
                    continue
                rows.append(_base_row(subject, activity, trial, split))

    stats = {
        "eval_protocol": eval_protocol,
        "fold": fold,
        "label_schema": LABEL_SCHEMA_V2,
        "train_subjects": sorted(train_subjects),
        "test_subjects": sorted(test_subjects),
        "total_events": len(rows),
        "per_split": dict(Counter(r["split"] for r in rows)),
        "per_client": defaultdict(lambda: Counter()),
    }
    for r in rows:
        stats["per_client"][f"subject_{r['subject']}"][r["split"]] += 1
    stats["per_client"] = {k: dict(v) for k, v in stats["per_client"].items()}
    return rows, stats


def build_participating_v2_manifest(
    protocol: str,
    sensor_events: set,
    camera_index: dict,
) -> tuple[list[dict], dict]:
    rows = []
    for subject in ALL_SUBJECTS:
        for activity in ACTIVITIES:
            for trial in TRIALS:
                key = norm_key(subject, activity, trial)
                if protocol == "dev":
                    if trial in DEV_TRAIN_TRIALS:
                        split = "train"
                    elif trial in DEV_VAL_TRIALS:
                        split = "val"
                    else:
                        continue
                else:
                    if trial in FINAL_TRAIN_TRIALS:
                        split = "train"
                    elif trial in FINAL_TEST_TRIALS:
                        split = "test"
                    else:
                        continue
                if key not in sensor_events:
                    continue
                if key not in camera_index or not camera_index[key]:
                    continue
                rows.append(_base_row(subject, activity, trial, split))

    stats = {
        "protocol": f"{protocol}_v2_fallpos",
        "label_schema": LABEL_SCHEMA_V2,
        "total_events": len(rows),
        "per_split": dict(Counter(r["split"] for r in rows)),
    }
    return rows, stats


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="构建 held-out 与 v2 fallpos manifest")
    parser.add_argument("--fold", type=int, default=None, help="0-4；省略则生成全部折")
    parser.add_argument("--eval-protocol", choices=["participating_v2", "heldout_b0", "heldout_b1", "all"], default="all")
    parser.add_argument("--output-dir", default=str(MANIFEST_DIR))
    args = parser.parse_args()

    load_subject_folds()
    df = load_sensor_dataframe()
    sensor_events = discover_available_events(df)
    camera_index = build_camera_index()
    out = Path(args.output_dir)

    folds = [args.fold] if args.fold is not None else list(range(5))

    if args.eval_protocol in ("participating_v2", "all"):
        for proto in ("dev", "final"):
            rows, _ = build_participating_v2_manifest(proto, sensor_events, camera_index)
            fname = f"events_{proto}_v2_fallpos.jsonl"
            write_jsonl(out / fname, rows)
            print(f"[{proto}_v2] {len(rows)} 事件 -> {out / fname}")

    for eval_proto in ("heldout_b0", "heldout_b1"):
        if args.eval_protocol not in (eval_proto, "all"):
            continue
        for fold in folds:
            rows, _ = build_heldout_manifest(eval_proto, fold, sensor_events, camera_index)
            fname = f"events_{eval_proto}_fold{fold}_v2.jsonl"
            write_jsonl(out / fname, rows)
            print(f"[{eval_proto} fold{fold}] {len(rows)} 事件 -> {out / fname}")


if __name__ == "__main__":
    main()
