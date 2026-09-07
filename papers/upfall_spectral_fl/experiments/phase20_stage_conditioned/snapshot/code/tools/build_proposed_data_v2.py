"""构建 v2 fallpos Proposed 数据（Fall=1 标签，独立目录）。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from constants import ALIGN_STEPS
from paths import (
    DATA_DIR,
    LABEL_SCHEMA_V2,
    MANIFEST_DIR,
    POSITIVE_LABEL_V2,
    PROTOCOL_DEV_V2,
    PROTOCOL_FINAL_V2,
    heldout_protocol_dir,
    strict_heldout_protocol_dir,
)
from sensor_io import binary_label_v2, extract_belt_imu, load_sensor_dataframe, norm_key


def load_manifest_jsonl(name: str) -> list[dict]:
    path = MANIFEST_DIR / name
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_samples(rows: list[dict], df, camera_feats: dict) -> dict[str, list]:
    splits: dict[str, list] = {}
    for row in rows:
        split = row["split"]
        key = norm_key(row["subject"], row["activity"], row["trial"])
        imu = extract_belt_imu(df, key)
        cam = camera_feats.get(row["event_id"])
        if imu is None or cam is None:
            continue
        if cam.shape != (ALIGN_STEPS, 1280):
            continue
        bl_v2 = binary_label_v2(row["activity"])
        sample = {
            "event_id": row["event_id"],
            "subject": row["subject"],
            "client_id": row["client_id"],
            "imu": imu.astype("float32"),
            "camera": cam.astype("float32"),
            "multiclass_label": row["multiclass_label"],
            "binary_label": bl_v2,
            "binary_label_v2": bl_v2,
            "label_schema": LABEL_SCHEMA_V2,
            "positive_label": POSITIVE_LABEL_V2,
        }
        splits.setdefault(split, []).append(sample)
    return splits


def save_splits(splits: dict[str, list], out_dir: Path, allowed_splits: set[str]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in allowed_splits:
        samples = splits.get(split_name, [])
        path = out_dir / f"{split_name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(samples, f)
        print(f"  {split_name}={len(samples)} -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol",
        choices=["dev_v2", "final_v2", "heldout", "strict_heldout", "all"],
        default="all",
    )
    parser.add_argument("--feature-path", default=str(DATA_DIR / "features" / "camera_mobilenet_v2" / "camera_features.pkl"))
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    parser.add_argument("--fold", type=int, default=None)
    args = parser.parse_args()

    with open(args.feature_path, "rb") as f:
        camera_feats = pickle.load(f)
    df = load_sensor_dataframe()
    out_root = Path(args.output_dir)

    tasks = []
    if args.protocol in ("dev_v2", "all"):
        tasks.append((PROTOCOL_DEV_V2, "events_dev_v2_fallpos.jsonl", {"train", "val"}))
    if args.protocol in ("final_v2", "all"):
        tasks.append((PROTOCOL_FINAL_V2, "events_final_v2_fallpos.jsonl", {"train", "test"}))
    if args.protocol in ("heldout", "all"):
        folds = [args.fold] if args.fold is not None else list(range(5))
        for fold in folds:
            for ep in ("heldout_b0", "heldout_b1"):
                proto_dir = heldout_protocol_dir(ep, fold)
                manifest = f"events_{ep}_fold{fold}_v2.jsonl"
                if ep == "heldout_b0":
                    allowed = {"train", "test"}
                else:
                    allowed = {"train", "adapt", "val", "test"}
                tasks.append((proto_dir, manifest, allowed))
    if args.protocol in ("strict_heldout", "all"):
        folds = [args.fold] if args.fold is not None else list(range(5))
        for fold in folds:
            tasks.append((
                strict_heldout_protocol_dir(fold),
                f"events_subject_heldout_strict_fold{fold}_v1.jsonl",
                {"train", "test"},
            ))

    for proto_dir, manifest_name, allowed in tasks:
        manifest_path = MANIFEST_DIR / manifest_name
        if not manifest_path.exists():
            print(f"跳过（manifest 不存在）: {manifest_path}")
            continue
        rows = load_manifest_jsonl(manifest_name)
        splits = build_samples(rows, df, camera_feats)
        out_dir = out_root / proto_dir / "proposed"
        print(f"[{proto_dir}]")
        save_splits(splits, out_dir, allowed)


if __name__ == "__main__":
    main()
