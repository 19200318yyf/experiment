"""构建 FL-FD 轨道 Belt-only 图像数据（dev: train/val；final: train/test）。"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image
from pyts.image import GramianAngularField

from constants import (
    ALL_SUBJECTS,
    IMAGE_SIZE,
    INPUT_MODES,
    SENSOR_SITE,
    TIME_STEPS,
)
from paths import DATA_DIR, MANIFEST_DIR, PROTOCOL_DEV, PROTOCOL_FINAL
from sensor_io import load_sensor_dataframe, list_camera_frame_paths, norm_key


def re_value(arr):
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr + np.abs(np.min(arr))
    peak = np.amax(arr)
    if peak != 0:
        arr = arr * (255.0 / peak)
    return np.expand_dims(arr, axis=0)


def resize_image(arr, size=IMAGE_SIZE):
    arr = np.asarray(arr)
    if arr.ndim == 2:
        img = Image.fromarray(arr.astype(np.float32), mode="F")
        return np.array(img.resize((size, size), Image.BILINEAR))
    channels = []
    for ch in arr:
        img = Image.fromarray(ch.astype(np.float32), mode="F")
        channels.append(np.array(img.resize((size, size), Image.BILINEAR)))
    return np.stack(channels, axis=0)


def compute_belt_gaf(df):
    gaf = GramianAngularField(method="summation")
    gaf_data = {}
    grouped = df.groupby(["Subject", "Activity", "Trial"])
    for key, value in grouped:
        segment = value.iloc[:TIME_STEPS]
        if len(segment) < TIME_STEPS:
            continue
        acc = np.sqrt(
            segment["BeltAccelerometer_x"] ** 2
            + segment["BeltAccelerometer_y"] ** 2
            + segment["BeltAccelerometer_z"] ** 2
        )
        ang = np.sqrt(
            segment["BeltAngularVelocity_x"] ** 2
            + segment["BeltAngularVelocity_y"] ** 2
            + segment["BeltAngularVelocity_z"] ** 2
        )
        gaf_acc = gaf.fit_transform(np.array(acc).reshape(1, -1))[0]
        gaf_ang = gaf.fit_transform(np.array(ang).reshape(1, -1))[0]
        if not np.allclose(gaf_acc, gaf_acc.T, atol=1e-6):
            raise AssertionError(f"GASF acc 应当近似对称: {norm_key(*key)}")
        if not np.allclose(gaf_ang, gaf_ang.T, atol=1e-6):
            raise AssertionError(f"GASF ang 应当近似对称: {norm_key(*key)}")
        gaf_data[norm_key(*key)] = np.dstack((gaf_acc, gaf_ang))
    return gaf_data


def _load_rgb_frame(path):
    arr = imageio.imread(path)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(arr).convert("RGB")


def process_camera_key(key):
    images = list_camera_frame_paths(key)
    if not images:
        return None, None
    gray_frames = []
    for img_path in images[:TIME_STEPS]:
        rgb = _load_rgb_frame(img_path)
        gray_frames.append(rgb.resize((TIME_STEPS, TIME_STEPS)).convert("L"))
    if len(gray_frames) < 2:
        frame = np.array(gray_frames[0], dtype=np.float64)
        diff = re_value(frame)
    else:
        deltas = []
        for i in range(len(gray_frames) - 1):
            a = np.array(gray_frames[i + 1], dtype=np.int32)
            b = np.array(gray_frames[i], dtype=np.int32)
            deltas.append(np.abs(a - b))
        diff = re_value(np.sum(deltas, axis=0))
    rgb_mid = _load_rgb_frame(images[min(len(images) // 2, len(images) - 1)])
    rgb_mid = np.array(rgb_mid.resize((TIME_STEPS, TIME_STEPS)), dtype=np.float64) / 255.0
    rgb_mid = np.transpose(rgb_mid, (2, 0, 1))
    diff_resized = resize_image(diff[0], IMAGE_SIZE)
    rgb_resized = resize_image(rgb_mid, IMAGE_SIZE)
    return diff_resized, rgb_resized


def _normalize_channels(tensor):
    out = np.asarray(tensor, dtype=np.float64).copy()
    for i in range(out.shape[0]):
        ch = out[i]
        lo, hi = float(ch.min()), float(ch.max())
        out[i] = (ch - lo) / (hi - lo) if hi > lo else 0.0
    return out


def build_tensor(gaf_pair, cam_diff, cam_rgb, mode):
    gaf_pair = resize_image(np.transpose(gaf_pair, (2, 0, 1)), IMAGE_SIZE)
    if mode in {"TS+C1", "TS+C2"}:
        cam = cam_diff / 255.0
        fused = np.stack([gaf_pair[0], gaf_pair[1], cam], axis=0)
        return _normalize_channels(fused)
    if mode == "TS":
        zeros = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
        fused = np.stack([gaf_pair[0], gaf_pair[1], zeros], axis=0)
        return _normalize_channels(fused)
    if mode == "C1":
        return _normalize_channels(cam_rgb)
    raise ValueError(mode)


def load_manifest_rows(protocol_name: str) -> list[dict]:
    fname = "events_dev_v1.jsonl" if protocol_name == PROTOCOL_DEV else "events_final_v1.jsonl"
    path = MANIFEST_DIR / fname
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def build_protocol(protocol_name: str, mode: str, output_root: Path):
    from sensor_io import build_camera_index
    build_camera_index()
    df = load_sensor_dataframe()
    gaf_data = compute_belt_gaf(df)
    rows = load_manifest_rows(protocol_name)
    splits: dict[str, list] = {"train": [], "val": [], "test": []}

    for row in rows:
        key = norm_key(row["subject"], row["activity"], row["trial"])
        if key not in gaf_data:
            continue
        diff_img, rgb_img = process_camera_key(key)
        if diff_img is None:
            continue
        tensor = build_tensor(gaf_data[key], diff_img, rgb_img, mode)
        sample = {
            "event_id": row["event_id"],
            "subject": row["subject"],
            "client_id": row["client_id"],
            "tensor": tensor.astype(np.float32),
            "multiclass_label": row["multiclass_label"],
            "binary_label": row["binary_label"],
        }
        splits[row["split"]].append(sample)

    out_dir = output_root / protocol_name / "flfd" / mode
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, samples in splits.items():
        if protocol_name == PROTOCOL_DEV and split_name == "test":
            continue
        if protocol_name == PROTOCOL_FINAL and split_name == "val":
            continue
        if not samples and split_name in {"train", "val", "test"}:
            if split_name == "val" and protocol_name == PROTOCOL_FINAL:
                continue
            if split_name == "test" and protocol_name == PROTOCOL_DEV:
                continue
        path = out_dir / f"{split_name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(samples, f)
        print(f"[{protocol_name}/{mode}] {split_name}={len(samples)} -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=INPUT_MODES + ["all"], default="TS+C1")
    parser.add_argument("--protocol", choices=["dev", "final", "all"], default="all")
    parser.add_argument("--output-dir", default=str(DATA_DIR))
    args = parser.parse_args()

    modes = INPUT_MODES if args.mode == "all" else [args.mode]
    protocols = [PROTOCOL_DEV, PROTOCOL_FINAL] if args.protocol == "all" else (
        [PROTOCOL_DEV] if args.protocol == "dev" else [PROTOCOL_FINAL]
    )
    out = Path(args.output_dir)
    for protocol in protocols:
        for mode in modes:
            build_protocol(protocol, mode, out)


if __name__ == "__main__":
    main()
