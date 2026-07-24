"""构建 v2 fallpos FL-FD 图像数据（Fall=1 标签，独立目录）。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from build_flfd_data import build_tensor, compute_belt_gaf, process_camera_key
from constants import INPUT_MODES
from paths import (
    DATA_DIR,
    LABEL_SCHEMA_V2,
    MANIFEST_DIR,
    POSITIVE_LABEL_V2,
    PROTOCOL_DEV_V2,
    PROTOCOL_FINAL_V2,
)
from sensor_io import build_camera_index, load_sensor_dataframe, norm_key


def load_manifest_jsonl(name: str) -> list[dict]:
    path = MANIFEST_DIR / name
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_protocol_v2(protocol_name: str, manifest_name: str, mode: str, output_root: Path, allowed_splits: set[str]):
    build_camera_index()
    df = load_sensor_dataframe()
    gaf_data = compute_belt_gaf(df)
    rows = load_manifest_jsonl(manifest_name)
    splits: dict[str, list] = {name: [] for name in allowed_splits}

    for row in rows:
        split = row["split"]
        if split not in allowed_splits:
            continue
        key = norm_key(row["subject"], row["activity"], row["trial"])
        if key not in gaf_data:
            continue
        diff_img, rgb_img = process_camera_key(key)
        if diff_img is None:
            continue
        tensor = build_tensor(gaf_data[key], diff_img, rgb_img, mode)
        bl_v2 = row["binary_label_v2"]
        sample = {
            "event_id": row["event_id"],
            "subject": row["subject"],
            "client_id": row["client_id"],
            "tensor": tensor.astype("float32"),
            "multiclass_label": row["multiclass_label"],
            "binary_label": bl_v2,
            "binary_label_v2": bl_v2,
            "label_schema": LABEL_SCHEMA_V2,
            "positive_label": POSITIVE_LABEL_V2,
        }
        splits[split].append(sample)

    out_dir = output_root / protocol_name / "flfd" / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{protocol_name}/{mode}]")
    for split_name in sorted(allowed_splits):
        samples = splits.get(split_name, [])
        path = out_dir / f"{split_name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(samples, f)
        print(f"  {split_name}={len(samples)} -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=INPUT_MODES + ["all"], default="TS+C1")
    parser.add_argument("--protocol", choices=["dev_v2", "final_v2", "all"], default="dev_v2")
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    args = parser.parse_args()

    modes = INPUT_MODES if args.mode == "all" else [args.mode]
    tasks = []
    if args.protocol in ("dev_v2", "all"):
        tasks.append((PROTOCOL_DEV_V2, "events_dev_v2_fallpos.jsonl", {"train", "val"}))
    if args.protocol in ("final_v2", "all"):
        tasks.append((PROTOCOL_FINAL_V2, "events_final_v2_fallpos.jsonl", {"train", "test"}))

    out = Path(args.output_dir)
    for protocol_name, manifest_name, allowed in tasks:
        for mode in modes:
            build_protocol_v2(protocol_name, manifest_name, mode, out, allowed)


if __name__ == "__main__":
    main()
