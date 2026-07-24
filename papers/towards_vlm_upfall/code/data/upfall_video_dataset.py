"""UPFall Camera1 视频事件数据集（复用 spectral manifest + 帧索引）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from paths import ALIGN_STEPS, EVENTS_DEV_V2  # noqa: E402

PAPERS_DIR = Path(__file__).resolve().parents[3]
SPECTRAL_TOOLS = PAPERS_DIR / "upfall_spectral_fl" / "code" / "tools"
if str(SPECTRAL_TOOLS) not in sys.path:
    sys.path.append(str(SPECTRAL_TOOLS))

from sensor_io import list_camera_frame_paths, norm_key  # noqa: E402


def uniform_sample_indices(n_frames: int, n_samples: int = ALIGN_STEPS) -> np.ndarray:
    if n_frames <= 0:
        return np.zeros(n_samples, dtype=int)
    return np.linspace(0, n_frames - 1, n_samples).astype(int)


def load_manifest_rows(manifest_path: Path | None = None, split: str | None = None) -> list[dict]:
    path = manifest_path or EVENTS_DEV_V2
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if split is not None and row.get("split") != split:
                continue
            rows.append(row)
    return rows


def load_event_frames(event_row: dict, max_frames: int = ALIGN_STEPS) -> list[Image.Image]:
    """均匀采样 Camera1 帧，返回 PIL RGB 列表。"""
    key = norm_key(event_row["subject"], event_row["activity"], event_row["trial"])
    paths = list_camera_frame_paths(key)
    if not paths:
        raise FileNotFoundError(f"无 Camera1 帧: {event_row['event_id']}")
    idx = uniform_sample_indices(len(paths), max_frames)
    frames: list[Image.Image] = []
    for i in idx:
        arr = imageio.imread(paths[int(i)])
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        frames.append(Image.fromarray(arr).convert("RGB"))
    return frames


def label_for_task(row: dict, task: str) -> int:
    if task == "multiclass":
        return int(row["multiclass_label"])
    # fall_positive_v2
    if "binary_label_v2" in row:
        return int(row["binary_label_v2"])
    return 1 if int(row["activity"]) <= 5 else 0


def build_samples(
    split: str,
    task: str = "binary",
    manifest_path: Path | None = None,
    max_samples: int | None = None,
) -> list[dict]:
    rows = load_manifest_rows(manifest_path, split=split)
    samples = []
    for row in rows:
        samples.append(
            {
                "event_id": row["event_id"],
                "subject": row["subject"],
                "activity": row["activity"],
                "trial": row["trial"],
                "split": row["split"],
                "label": label_for_task(row, task),
                "task": task,
            }
        )
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples
