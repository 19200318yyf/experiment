"""构建 Proposed 轨道数据：Belt IMU [140,6] + Camera [32,1280]。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from constants import ALIGN_STEPS, TIME_STEPS
from paths import DATA_DIR, MANIFEST_DIR, PROTOCOL_DEV, PROTOCOL_FINAL
from sensor_io import extract_belt_imu, load_sensor_dataframe, norm_key


def load_manifest_rows(protocol_name: str) -> list[dict]:
    fname = "events_dev_v1.jsonl" if protocol_name == PROTOCOL_DEV else "events_final_v1.jsonl"
    path = MANIFEST_DIR / fname
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def load_camera_features(feature_path: Path) -> dict:
    with open(feature_path, "rb") as f:
        return pickle.load(f)


def build_protocol(protocol_name: str, feature_path: Path, output_root: Path):
    df = load_sensor_dataframe()
    camera_feats = load_camera_features(feature_path)
    rows = load_manifest_rows(protocol_name)
    splits: dict[str, list] = {"train": [], "val": [], "test": []}

    for row in rows:
        key = norm_key(row["subject"], row["activity"], row["trial"])
        imu = extract_belt_imu(df, key)
        cam = camera_feats.get(row["event_id"])
        if imu is None or cam is None:
            continue
        if cam.shape != (ALIGN_STEPS, 1280):
            continue
        sample = {
            "event_id": row["event_id"],
            "subject": row["subject"],
            "client_id": row["client_id"],
            "imu": imu.astype(np.float32),
            "camera": cam.astype(np.float32),
            "multiclass_label": row["multiclass_label"],
            "binary_label": row["binary_label"],
        }
        splits[row["split"]].append(sample)

    out_dir = output_root / protocol_name / "proposed"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name, samples in splits.items():
        if protocol_name == PROTOCOL_DEV and split_name == "test":
            continue
        if protocol_name == PROTOCOL_FINAL and split_name == "val":
            continue
        path = out_dir / f"{split_name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(samples, f)
        print(f"[proposed/{protocol_name}] {split_name}={len(samples)} -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", choices=["dev", "final", "all"], default="all")
    parser.add_argument("--feature-path", default=str(DATA_DIR / "features" / "camera_mobilenet_v2" / "camera_features.pkl"))
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    args = parser.parse_args()
    protocols = [PROTOCOL_DEV, PROTOCOL_FINAL] if args.protocol == "all" else (
        [PROTOCOL_DEV] if args.protocol == "dev" else [PROTOCOL_FINAL]
    )
    for p in protocols:
        build_protocol(p, Path(args.feature_path), Path(args.output_dir))


if __name__ == "__main__":
    main()
