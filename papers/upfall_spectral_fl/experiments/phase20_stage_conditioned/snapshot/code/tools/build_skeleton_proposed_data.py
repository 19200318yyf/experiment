"""构建骨架实验数据：Belt IMU [140,6] + 骨架 [32,J,3]（独立于 proposed/）。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from constants import ALIGN_STEPS, TIME_STEPS
from paths import DATA_DIR, MANIFEST_DIR, PROTOCOL_DEV, PROTOCOL_FINAL
from sensor_io import extract_belt_imu, load_sensor_dataframe, norm_key

NUM_JOINTS = 33


def load_manifest_rows(protocol_name: str) -> list[dict]:
    fname = "events_dev_v1.jsonl" if protocol_name == PROTOCOL_DEV else "events_final_v1.jsonl"
    path = MANIFEST_DIR / fname
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_skeleton_features(feature_path: Path) -> dict:
    with open(feature_path, "rb") as f:
        return pickle.load(f)


def build_protocol(protocol_name: str, feature_path: Path, output_root: Path):
    df = load_sensor_dataframe()
    skeleton_feats = load_skeleton_features(feature_path)
    rows = load_manifest_rows(protocol_name)
    splits: dict[str, list] = {"train": [], "val": [], "test": []}
    skipped = 0

    for row in rows:
        key = norm_key(row["subject"], row["activity"], row["trial"])
        imu = extract_belt_imu(df, key)
        sk = skeleton_feats.get(row["event_id"])
        if imu is None or sk is None:
            skipped += 1
            continue
        joints = sk["joints"]
        if joints.shape != (ALIGN_STEPS, NUM_JOINTS, 3):
            skipped += 1
            continue
        if imu.shape[0] != TIME_STEPS:
            skipped += 1
            continue
        sample = {
            "event_id": row["event_id"],
            "subject": row["subject"],
            "client_id": row["client_id"],
            "imu": imu.astype(np.float32),
            "skeleton": {
                "joints": joints.astype(np.float32),
                "velocity": sk["velocity"].astype(np.float32),
                "engineered": sk["engineered"].astype(np.float32),
                "valid_ratio": float(sk.get("valid_ratio", 0.0)),
                "interp_ratio": float(sk.get("interp_ratio", 0.0)),
            },
            "multiclass_label": row["multiclass_label"],
            "binary_label": row["binary_label"],
        }
        splits[row["split"]].append(sample)

    out_dir = output_root / protocol_name / "proposed_skeleton"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, samples in splits.items():
        if protocol_name == PROTOCOL_DEV and split_name == "test":
            continue
        if protocol_name == PROTOCOL_FINAL and split_name == "val":
            continue
        path = out_dir / f"{split_name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(samples, f)
        print(f"[proposed_skeleton/{protocol_name}] {split_name}={len(samples)} -> {path}")
    print(f"[proposed_skeleton/{protocol_name}] 跳过 {skipped} 条（缺 IMU 或骨架）")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["dev", "final", "all"], default="all")
    parser.add_argument(
        "--feature-path",
        default=str(DATA_DIR / "features" / "skeleton_mediapipe_pose_v1" / "skeleton_features.pkl"),
    )
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    args = parser.parse_args()
    protocols = [PROTOCOL_DEV, PROTOCOL_FINAL] if args.protocol == "all" else (
        [PROTOCOL_DEV] if args.protocol == "dev" else [PROTOCOL_FINAL]
    )
    for p in protocols:
        build_protocol(p, Path(args.feature_path), Path(args.output_dir))


if __name__ == "__main__":
    main()
