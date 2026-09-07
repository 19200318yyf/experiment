"""传感器 CSV 读取与 Belt IMU 序列提取。"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from constants import (
    ALL_SUBJECTS,
    BELT_COLUMNS,
    EXCLUDED_SUBJECTS,
    KEEP_COLUMNS,
    SENSOR_COLUMNS,
    TIME_STEPS,
)
from paths import DATASET_DIR

SENSOR_CSV = DATASET_DIR / "CompleteDataSet.csv"
CAMERA_DIR = DATASET_DIR / "camera"


def norm_key(subject: int, activity: int, trial: int | str) -> tuple[str, str, str]:
    return str(int(subject)), str(int(activity)), str(int(trial))


def event_id(subject: int, activity: int, trial: int | str) -> str:
    return f"S{int(subject):02d}_A{int(activity):02d}_T{int(trial)}"


def load_sensor_dataframe() -> pd.DataFrame:
    if not SENSOR_CSV.exists():
        raise FileNotFoundError(f"缺少传感器文件: {SENSOR_CSV}")
    sensor_file = pd.read_csv(SENSOR_CSV, skiprows=2, header=None)
    time = pd.to_datetime(sensor_file.iloc[:, 0], format="%Y-%m-%dT%H:%M:%S.%f", errors="coerce")
    values = np.array(sensor_file.iloc[:, KEEP_COLUMNS], dtype=float)
    df = pd.DataFrame(values, index=time, columns=SENSOR_COLUMNS)
    for col in ["Subject", "Activity", "Trial"]:
        df[col] = df[col].astype(int)
    return df[~df["Subject"].isin(EXCLUDED_SUBJECTS)]


def discover_available_events(df: pd.DataFrame) -> set[tuple[str, str, str]]:
    events = set()
    grouped = df.groupby(["Subject", "Activity", "Trial"])
    for key, value in grouped:
        if len(value) >= TIME_STEPS:
            events.add(norm_key(*key))
    return events


def extract_belt_imu(df: pd.DataFrame, key: tuple[str, str, str]) -> np.ndarray | None:
    """返回 [TIME_STEPS, 6]，不足零填充。"""
    subject, activity, trial = int(key[0]), int(key[1]), int(key[2])
    mask = (
        (df["Subject"] == subject)
        & (df["Activity"] == activity)
        & (df["Trial"] == trial)
    )
    segment = df.loc[mask].iloc[:TIME_STEPS]
    if segment.empty:
        return None
    imu = segment[BELT_COLUMNS[:6]].to_numpy(dtype=np.float32)
    if imu.shape[0] < TIME_STEPS:
        pad = np.zeros((TIME_STEPS - imu.shape[0], 6), dtype=np.float32)
        imu = np.vstack([imu, pad])
    return imu


def multiclass_label(activity: int) -> int:
    return int(activity) - 1


def binary_label(activity: int) -> int:
    """v1 标签：Fall=0, ADL=1（保留兼容旧实验）。"""
    return 0 if int(activity) <= 5 else 1


def binary_label_v2(activity: int) -> int:
    """v2 标签：Fall=1, ADL=0（phase5 新实验统一使用）。"""
    return 1 if int(activity) <= 5 else 0


def subject_to_client_id(subject: int) -> int:
    return ALL_SUBJECTS.index(int(subject))


def parse_camera_folder_key(folder_name: str) -> tuple[str, str, str] | None:
    match = re.search(r"Subject(\d+)_Activity(\d+)_Trial(\d+)", folder_name, re.IGNORECASE)
    if match:
        return norm_key(match.group(1), match.group(2), match.group(3))
    match = re.search(r"S(\d+)A(\d+)T(\d+)", folder_name, re.IGNORECASE)
    if match:
        return norm_key(match.group(1), match.group(2), match.group(3))
    return None


_CAMERA_INDEX: dict[tuple[str, str, str], list[Path]] | None = None


def build_camera_index() -> dict[tuple[str, str, str], list[Path]]:
    """一次性遍历 camera 目录，建立 event_key -> 帧路径 索引。"""
    global _CAMERA_INDEX
    if _CAMERA_INDEX is not None:
        return _CAMERA_INDEX
    index: dict[tuple[str, str, str], list[Path]] = {}
    if not CAMERA_DIR.exists():
        _CAMERA_INDEX = index
        return index
    import os
    for root, _, files in os.walk(CAMERA_DIR):
        root_path = Path(root)
        parsed = parse_camera_folder_key(root_path.name)
        if parsed is None:
            continue
        imgs = sorted(
            root_path / name
            for name in files
            if name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        )
        if imgs:
            index[parsed] = imgs
    _CAMERA_INDEX = index
    return index


def list_camera_frame_paths(key: tuple[str, str, str]) -> list[Path]:
    """列出某事件 Camera1 帧路径（已排序）。"""
    return build_camera_index().get(key, [])
