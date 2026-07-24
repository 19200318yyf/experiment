"""构建 v2 fallpos 骨架实验数据。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from constants import ALIGN_STEPS, TIME_STEPS
from paths import DATA_DIR, LABEL_SCHEMA_V2, MANIFEST_DIR, POSITIVE_LABEL_V2, PROTOCOL_DEV_V2, PROTOCOL_FINAL_V2
from sensor_io import binary_label_v2, extract_belt_imu, load_sensor_dataframe, norm_key

NUM_JOINTS = 33


def load_manifest(name: str) -> list[dict]:
    with open(MANIFEST_DIR / name, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build(protocol_key: str, manifest_name: str, feature_path: Path, output_root: Path) -> None:
    df = load_sensor_dataframe()
    with open(feature_path, "rb") as f:
        skeleton_feats = pickle.load(f)
    rows = load_manifest(manifest_name)
    splits: dict[str, list] = {}
    for row in rows:
        key = norm_key(row["subject"], row["activity"], row["trial"])
        imu = extract_belt_imu(df, key)
        sk = skeleton_feats.get(row["event_id"])
        if imu is None or sk is None:
            continue
        joints = sk["joints"]
        if joints.shape != (ALIGN_STEPS, NUM_JOINTS, 3) or imu.shape[0] != TIME_STEPS:
            continue
        bl = binary_label_v2(row["activity"])
        sample = {
            "event_id": row["event_id"],
            "subject": row["subject"],
            "client_id": row["client_id"],
            "imu": imu.astype("float32"),
            "joints": joints.astype("float32"),
            "skeleton": {
                "joints": joints.astype("float32"),
                "velocity": sk["velocity"].astype("float32"),
                "engineered": sk["engineered"].astype("float32"),
            },
            "multiclass_label": row["multiclass_label"],
            "binary_label": bl,
            "binary_label_v2": bl,
            "label_schema": LABEL_SCHEMA_V2,
            "positive_label": POSITIVE_LABEL_V2,
        }
        splits.setdefault(row["split"], []).append(sample)

    out_dir = output_root / protocol_key / "proposed_skeleton"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, samples in splits.items():
        if protocol_key == PROTOCOL_DEV_V2 and split_name == "test":
            continue
        if protocol_key == PROTOCOL_FINAL_V2 and split_name == "val":
            continue
        p = out_dir / f"{split_name}.pkl"
        with open(p, "wb") as f:
            pickle.dump(samples, f)
        print(f"[{protocol_key}] skeleton {split_name}={len(samples)} -> {p}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-path", default=str(DATA_DIR / "features" / "skeleton_mediapipe_pose_v1" / "skeleton_features.pkl"))
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    args = parser.parse_args()
    fp = Path(args.feature_path)
    out = Path(args.output_dir)
    build(PROTOCOL_DEV_V2, "events_dev_v2_fallpos.jsonl", fp, out)
    build(PROTOCOL_FINAL_V2, "events_final_v2_fallpos.jsonl", fp, out)


if __name__ == "__main__":
    main()
