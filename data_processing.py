"""Preprocess UP-Fall sensor + camera data into fused 3-channel images."""
import argparse
import os
import pickle
import re
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pandas as pd
from PIL import Image
from pyts.image import GramianAngularField

from config import (
    ALL_SUBJECTS,
    CAMERA_DIR,
    CAMERA_RESIZED_OF_CSV,
    EXCLUDED_SUBJECTS,
    IMAGE_SIZE,
    INPUT_MODES,
    KEEP_COLUMNS,
    OF_GRID_SIZE,
    PROCESSED_DIR,
    SENSOR_COLUMNS,
    SENSOR_CSV,
    SENSOR_SITES,
    TIME_STEPS,
)


def re_value(arr):
    """Normalize array to [0, 255] and add channel dimension."""
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr + np.abs(np.min(arr))
    peak = np.amax(arr)
    if peak != 0:
        arr = arr * (255.0 / peak)
    return np.expand_dims(arr, axis=0)


def resize_image(arr, size=IMAGE_SIZE):
    """Resize 2D array or 3D (C,H,W) to target spatial size."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        img = Image.fromarray(arr.astype(np.float32), mode="F")
        resized = np.array(img.resize((size, size), Image.BILINEAR))
        return resized
    channels = []
    for ch in arr:
        img = Image.fromarray(ch.astype(np.float32), mode="F")
        channels.append(np.array(img.resize((size, size), Image.BILINEAR)))
    return np.stack(channels, axis=0)


def _norm_key(subject, activity, trial):
    return (str(int(subject)), str(int(activity)), str(int(trial)))


def load_sensor_dataframe(filter_subject=None, filter_activity=None):
    if not SENSOR_CSV.exists() or SENSOR_CSV.stat().st_size < 1000:
        raise FileNotFoundError(
            f"Missing or empty sensor file: {SENSOR_CSV}. "
            "Run scripts/download_upfall.py first."
        )
    sensor_file = pd.read_csv(SENSOR_CSV, skiprows=2, header=None)
    time = pd.to_datetime(sensor_file.iloc[:, 0], format="%Y-%m-%dT%H:%M:%S.%f", errors="coerce")
    values = np.array(sensor_file.iloc[:, KEEP_COLUMNS], dtype=float)
    df = pd.DataFrame(values, index=time, columns=SENSOR_COLUMNS)
    for col in ["Subject", "Activity", "Trial"]:
        df[col] = df[col].astype(int)
    df = df[~df["Subject"].isin(EXCLUDED_SUBJECTS)]
    if filter_subject is not None:
        df = df[df["Subject"] == int(filter_subject)]
    if filter_activity is not None:
        df = df[df["Activity"] == int(filter_activity)]
    return df


def compute_gaf_maps(df):
    gaf = GramianAngularField(method="difference")
    gaf_data = {}

    grouped = df.groupby(["Subject", "Activity", "Trial"])
    for key, value in grouped:
        segment = value.iloc[:TIME_STEPS]
        if len(segment) < TIME_STEPS:
            continue
        site_maps = {}
        for site in SENSOR_SITES:
            acc = np.sqrt(
                segment[f"{site}Accelerometer_x"] ** 2
                + segment[f"{site}Accelerometer_y"] ** 2
                + segment[f"{site}Accelerometer_z"] ** 2
            )
            ang = np.sqrt(
                segment[f"{site}AngularVelocity_x"] ** 2
                + segment[f"{site}AngularVelocity_y"] ** 2
                + segment[f"{site}AngularVelocity_z"] ** 2
            )
            gaf_acc = gaf.fit_transform(np.array(acc).reshape(1, -1))[0]
            gaf_ang = gaf.fit_transform(np.array(ang).reshape(1, -1))[0]
            site_maps[site] = np.dstack((gaf_acc, gaf_ang))
        gaf_data[_norm_key(*key)] = site_maps
    return gaf_data


def _parse_folder_key(folder_name):
    """Parse subject/activity/trial from UP-Fall folder naming patterns."""
    match = re.search(r"Subject(\d+)_Activity(\d+)_Trial(\d+)", folder_name, re.IGNORECASE)
    if match:
        return _norm_key(match.group(1), match.group(2), match.group(3))
    match = re.search(r"S(\d+)A(\d+)T(\d+)", folder_name, re.IGNORECASE)
    if match:
        return _norm_key(match.group(1), match.group(2), match.group(3))
    nums = re.findall(r"\d+", folder_name)
    if len(nums) >= 3:
        return _norm_key(nums[-3], nums[-2], nums[-1])
    return None


def _detect_camera_id(folder_name, parent_parts):
    text = "/".join(parent_parts + [folder_name]).lower()
    if "camera2" in text or "_c2" in text or "cam2" in text:
        return "C2"
    if "camera1" in text or "_c1" in text or "cam1" in text:
        return "C1"
    if folder_name.lower().startswith("camera2"):
        return "C2"
    if folder_name.lower().startswith("camera1"):
        return "C1"
    return "C1"


def _load_rgb_frame(path):
    arr = imageio.imread(path)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    return Image.fromarray(arr).convert("RGB")


def process_camera_folder(folder_path):
    images = sorted(
        [p for p in Path(folder_path).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
    )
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


def discover_camera_data():
    if not CAMERA_DIR.exists():
        raise FileNotFoundError(f"Camera directory not found: {CAMERA_DIR}")

    camera_data = {"C1": {}, "C2": {}}
    for root, dirs, files in os.walk(CAMERA_DIR):
        root_path = Path(root)
        image_files = [f for f in files if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
        if not image_files:
            continue
        key = _parse_folder_key(root_path.name)
        if key is None:
            continue
        cam_id = _detect_camera_id(root_path.name, [p.name for p in root_path.parents])
        diff_img, rgb_img = process_camera_folder(root)
        if diff_img is None:
            continue
        camera_data[cam_id][key] = {"diff": diff_img, "rgb": rgb_img}

    if not camera_data["C1"] and not camera_data["C2"]:
        # Fallback: treat each immediate subfolder under camera/ as one sequence (legacy layout)
        for entry in sorted(CAMERA_DIR.iterdir()):
            if not entry.is_dir():
                continue
            key = _parse_folder_key(entry.name)
            if key is None:
                continue
            diff_img, rgb_img = process_camera_folder(entry)
            if diff_img is None:
                continue
            cam_id = _detect_camera_id(entry.name, [])
            camera_data[cam_id][key] = {"diff": diff_img, "rgb": rgb_img}

    return camera_data


def _row_to_of_grid(row, cam_id="C1", grid_size=OF_GRID_SIZE):
    """Parse one row of CameraResizedOF.csv into a 20x20 grid."""
    mat = np.zeros((grid_size, grid_size), dtype=np.float64)
    prefix = f"{cam_id}("
    for col in row.index:
        if not isinstance(col, str) or not col.startswith(prefix):
            continue
        coords = col[len(prefix) : -1]
        i, j = (int(x) for x in coords.split(";"))
        mat[i, j] = float(row[col])
    return mat


def _process_of_segment(grp, cam_id="C1"):
    """Temporal frame-difference on resized optical-flow grids (like RGB pipeline)."""
    maps = [_row_to_of_grid(row, cam_id) for _, row in grp.iloc[:TIME_STEPS].iterrows()]
    if len(maps) < 2:
        diff = re_value(maps[0])
    else:
        deltas = [np.abs(maps[i + 1] - maps[i]) for i in range(len(maps) - 1)]
        diff = re_value(np.sum(deltas, axis=0))
    return resize_image(diff[0], IMAGE_SIZE)


def discover_resized_of_camera_data(csv_path=None, cam_ids=("C1", "C2")):
    csv_path = Path(csv_path or CAMERA_RESIZED_OF_CSV)
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing resized OF file: {csv_path}")

    df = pd.read_csv(csv_path)
    camera_data = {cid: {} for cid in cam_ids}
    for (subject, activity, trial), grp in df.groupby(["Subject", "Activity", "Trial"]):
        if int(subject) in EXCLUDED_SUBJECTS:
            continue
        key = _norm_key(subject, activity, trial)
        for cam_id in cam_ids:
            prefix = f"{cam_id}("
            if not any(str(c).startswith(prefix) for c in df.columns):
                continue
            if len(grp) < 1:
                continue
            diff_img = _process_of_segment(grp, cam_id)
            camera_data[cam_id][key] = {"diff": diff_img, "rgb": diff_img}
    return camera_data


def _normalize_channels(tensor):
    """将三通道各自 min-max 归一化到 [0, 1]，统一 GAF 与相机通道尺度。"""
    out = np.asarray(tensor, dtype=np.float64).copy()
    for i in range(out.shape[0]):
        ch = out[i]
        lo, hi = float(ch.min()), float(ch.max())
        if hi > lo:
            out[i] = (ch - lo) / (hi - lo)
        else:
            out[i] = 0.0
    return out


def build_sample_tensor(gaf_pair, camera_entry, mode):
    """构建 3×70×70 融合张量，各通道分别缩放后统一到 [0, 1]。"""
    gaf_pair = resize_image(np.transpose(gaf_pair, (2, 0, 1)), IMAGE_SIZE)

    if mode in {"TS+C1", "TS+C2"}:
        cam_key = "C1" if mode == "TS+C1" else "C2"
        cam = camera_entry[cam_key]["diff"] / 255.0
        fused = np.stack([gaf_pair[0], gaf_pair[1], cam], axis=0)
        return _normalize_channels(fused)

    if mode == "TS":
        zeros = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float64)
        fused = np.stack([gaf_pair[0], gaf_pair[1], zeros], axis=0)
        return _normalize_channels(fused)

    if mode == "C1":
        return _normalize_channels(camera_entry["C1"]["rgb"])

    if mode == "C2":
        return _normalize_channels(camera_entry["C2"]["rgb"])

    raise ValueError(f"Unknown mode: {mode}")


def activity_label(activity):
    return int(activity) - 1


def binary_label(activity):
    return 0 if int(activity) <= 5 else 1


def process_mode(
    mode,
    output_dir=PROCESSED_DIR,
    camera_source="frames",
    resized_of_csv=None,
    filter_subject=None,
    filter_activity=None,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_sensor_dataframe(filter_subject, filter_activity)
    gaf_data = compute_gaf_maps(df)
    if camera_source == "resized_of":
        camera_data = discover_resized_of_camera_data(resized_of_csv)
    else:
        camera_data = discover_camera_data()

    if mode in {"TS+C1", "C1"} and not camera_data["C1"]:
        raise RuntimeError("Camera1 data not found for mode " + mode)
    if mode in {"TS+C2", "C2"} and not camera_data["C2"]:
        if camera_data["C1"]:
            camera_data["C2"] = camera_data["C1"]
        else:
            raise RuntimeError("Camera2 data not found for mode " + mode)

    train_data = {}
    test_data = {}

    for key, site_maps in gaf_data.items():
        cam_entry = {
            "C1": camera_data["C1"].get(key),
            "C2": camera_data["C2"].get(key, camera_data["C1"].get(key)),
        }
        if mode in {"TS+C1", "C1"} and cam_entry["C1"] is None:
            continue
        if mode in {"TS+C2", "C2"} and cam_entry["C2"] is None:
            continue

        samples = []
        for site in SENSOR_SITES:
            tensor = build_sample_tensor(site_maps[site], cam_entry, mode)
            samples.append(tensor)

        record = {
            "subject": int(key[0]),
            "activity": int(key[1]),
            "trial": int(key[2]),
            "multiclass_label": activity_label(key[1]),
            "binary_label": binary_label(key[1]),
            "samples": samples,
        }

        if key[2] in {"1", "2"}:
            train_data[key] = record
        elif key[2] == "3":
            test_data[key] = record

    train_path = output_dir / f"Train_{mode}.pkl"
    test_path = output_dir / f"Test_{mode}.pkl"
    with open(train_path, "wb") as f:
        pickle.dump(train_data, f)
    with open(test_path, "wb") as f:
        pickle.dump(test_data, f)

    print(f"[{mode}] train={len(train_data)} test={len(test_data)} -> {train_path}")
    return train_path, test_path


def main():
    parser = argparse.ArgumentParser(description="Preprocess UP-Fall data for FL-FD")
    parser.add_argument("--mode", choices=INPUT_MODES + ["all"], default="all")
    parser.add_argument("--output-dir", default=str(PROCESSED_DIR))
    parser.add_argument(
        "--camera-source",
        choices=["frames", "resized_of"],
        default="frames",
        help="frames: RGB zips under dataset/camera; resized_of: CameraResizedOF.csv",
    )
    parser.add_argument("--resized-of-csv", default=str(CAMERA_RESIZED_OF_CSV))
    parser.add_argument("--filter-subject", type=int, default=None)
    parser.add_argument("--filter-activity", type=int, default=None)
    args = parser.parse_args()

    modes = INPUT_MODES if args.mode == "all" else [args.mode]
    for mode in modes:
        process_mode(
            mode,
            args.output_dir,
            camera_source=args.camera_source,
            resized_of_csv=args.resized_of_csv,
            filter_subject=args.filter_subject,
            filter_activity=args.filter_activity,
        )


if __name__ == "__main__":
    main()
