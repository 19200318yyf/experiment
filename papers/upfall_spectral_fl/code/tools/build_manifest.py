"""生成权威事件 manifest（dev / final 双协议）。"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from constants import (
    ACTIVITIES,
    ALL_SUBJECTS,
    CAMERA_VIEW,
    DEV_TEST_TRIALS,
    DEV_TRAIN_TRIALS,
    DEV_VAL_TRIALS,
    FINAL_TEST_TRIALS,
    FINAL_TRAIN_TRIALS,
    SENSOR_SITE,
    TRIALS,
)
from paths import MANIFEST_DIR
from sensor_io import (
    build_camera_index,
    discover_available_events,
    event_id,
    load_sensor_dataframe,
    multiclass_label,
    binary_label,
    norm_key,
    subject_to_client_id,
)


def expected_events() -> list[tuple[str, str, str]]:
    out = []
    for subject in ALL_SUBJECTS:
        for activity in ACTIVITIES:
            for trial in TRIALS:
                out.append(norm_key(subject, activity, trial))
    return out


def assign_split(trial: str, protocol: str) -> str | None:
    if protocol == "dev":
        if trial in DEV_TRAIN_TRIALS:
            return "train"
        if trial in DEV_VAL_TRIALS:
            return "val"
        return None
    if protocol == "final":
        if trial in FINAL_TRAIN_TRIALS:
            return "train"
        if trial in FINAL_TEST_TRIALS:
            return "test"
    return None


def build_manifest(protocol: str, sensor_events: set[tuple[str, str, str]], camera_index: dict) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    missing = []
    no_camera = []

    for key in expected_events():
        split = assign_split(key[2], protocol)
        if split is None:
            continue
        if key not in sensor_events:
            missing.append(event_id(int(key[0]), int(key[1]), int(key[2])))
            continue
        if key not in camera_index or not camera_index[key]:
            no_camera.append(event_id(int(key[0]), int(key[1]), int(key[2])))
            continue

        subject = int(key[0])
        activity = int(key[1])
        rows.append(
            {
                "event_id": event_id(subject, activity, key[2]),
                "subject": subject,
                "activity": activity,
                "trial": int(key[2]),
                "split": split,
                "client_id": subject_to_client_id(subject),
                "sensor_site": SENSOR_SITE,
                "camera": CAMERA_VIEW,
                "multiclass_label": multiclass_label(activity),
                "binary_label": binary_label(activity),
            }
        )

    stats = compute_stats(rows, missing, no_camera, protocol)
    return rows, stats


def compute_stats(rows: list[dict], missing: list[str], no_camera: list[str], protocol: str) -> dict:
    per_client = defaultdict(lambda: Counter())
    per_class = Counter()
    per_split = Counter()

    for row in rows:
        cid = row["client_id"]
        per_client[cid][row["split"]] += 1
        per_class[row["multiclass_label"]] += 1
        per_split[row["split"]] += 1

    client_summary = {}
    for subject in ALL_SUBJECTS:
        cid = subject_to_client_id(subject)
        client_summary[f"subject_{subject}"] = dict(per_client[cid])

    return {
        "protocol": protocol,
        "sensor_site": SENSOR_SITE,
        "camera": CAMERA_VIEW,
        "total_events": len(rows),
        "per_split": dict(per_split),
        "per_class_multiclass": {str(k): v for k, v in sorted(per_class.items())},
        "per_client": client_summary,
        "missing_sensor_events": missing,
        "missing_camera_events": no_camera,
        "expected_dev_train_per_client": 11,
        "expected_dev_val_per_client": 11,
        "expected_final_train_per_client": 22,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="构建 UP-Fall 事件 manifest")
    parser.add_argument("--output-dir", default=str(MANIFEST_DIR))
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = load_sensor_dataframe()
    sensor_events = discover_available_events(df)
    camera_index = build_camera_index()

    dev_rows, dev_stats = build_manifest("dev", sensor_events, camera_index)
    final_rows, final_stats = build_manifest("final", sensor_events, camera_index)

    write_jsonl(out / "events_dev_v1.jsonl", dev_rows)
    write_jsonl(out / "events_final_v1.jsonl", final_rows)

    stats = {"dev_v1": dev_stats, "final_v1": final_stats}
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"dev 事件数: {len(dev_rows)} -> {out / 'events_dev_v1.jsonl'}")
    print(f"final 事件数: {len(final_rows)} -> {out / 'events_final_v1.jsonl'}")
    print(f"统计: {out / 'stats.json'}")


if __name__ == "__main__":
    main()
