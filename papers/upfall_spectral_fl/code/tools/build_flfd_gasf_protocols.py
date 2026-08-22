#!/usr/bin/env python3
"""Build GASF FL-FD tensors once, then write dev / final / strict-fold pickles."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
TOOLS = CODE / "tools"
for path in (str(CODE), str(TOOLS)):
    if path not in sys.path:
        sys.path.insert(0, path)

from build_flfd_data import build_tensor, compute_belt_gaf, process_camera_key  # noqa: E402
from paths import (  # noqa: E402
    DATA_DIR,
    LABEL_SCHEMA_V2,
    MANIFEST_DIR,
    POSITIVE_LABEL_V2,
    PROTOCOL_DEV_V2,
    PROTOCOL_FINAL_V2,
)
from sensor_io import build_camera_index, load_sensor_dataframe, norm_key  # noqa: E402

STRICT_NAME = "protocol_subject_heldout_strict_fold{fold}_v1_fallpos"


def load_jsonl(name: str) -> list[dict]:
    rows = []
    with (MANIFEST_DIR / name).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def sample_from_row(row: dict, tensor) -> dict:
    bl_v2 = row["binary_label_v2"]
    return {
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


def write_protocol(output_root: Path, protocol_name: str, mode: str, splits: dict[str, list]) -> None:
    out_dir = output_root / protocol_name / "flfd" / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{protocol_name}/{mode}]")
    for split_name, samples in splits.items():
        path = out_dir / f"{split_name}.pkl"
        with path.open("wb") as handle:
            pickle.dump(samples, handle)
        print(f"  {split_name}={len(samples)} -> {path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="TS+C1")
    parser.add_argument("--output-dir", default=str(DATA_DIR / "flfd_gasf"))
    parser.add_argument("--skip-dev", action="store_true")
    args = parser.parse_args()
    output_root = Path(args.output_dir)
    mode = args.mode

    print("indexing camera and computing GASF once")
    build_camera_index()
    gaf_data = compute_belt_gaf(load_sensor_dataframe())
    camera_cache: dict[tuple, tuple] = {}

    def tensor_for(row: dict):
        key = norm_key(row["subject"], row["activity"], row["trial"])
        if key not in gaf_data:
            return None
        if key not in camera_cache:
            camera_cache[key] = process_camera_key(key)
        diff_img, rgb_img = camera_cache[key]
        if diff_img is None:
            return None
        return build_tensor(gaf_data[key], diff_img, rgb_img, mode)

    tasks = []
    if not args.skip_dev:
        tasks.append((PROTOCOL_DEV_V2, "events_dev_v2_fallpos.jsonl", ("train", "val")))
    tasks.append((PROTOCOL_FINAL_V2, "events_final_v2_fallpos.jsonl", ("train", "test")))
    for fold in range(5):
        tasks.append((
            STRICT_NAME.format(fold=fold),
            f"events_subject_heldout_strict_fold{fold}_v1.jsonl",
            ("train", "test"),
        ))

    for protocol_name, manifest_name, allowed in tasks:
        splits = {name: [] for name in allowed}
        for row in load_jsonl(manifest_name):
            split = row["split"]
            if split not in splits:
                continue
            tensor = tensor_for(row)
            if tensor is None:
                continue
            splits[split].append(sample_from_row(row, tensor))
        write_protocol(output_root, protocol_name, mode, splits)
    print("flfd gasf protocols ready")


if __name__ == "__main__":
    main()
