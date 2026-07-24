"""TCNTE-MP-32 骨架数据集。"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from constants import ALIGN_STEPS
from skeleton_io import CONF_THRESHOLD, uniform_sample_indices

# 输入模式
INPUT_XY = 66
INPUT_XYV = 99
INPUT_XYVM = 132


def joints_to_channels(joints: np.ndarray, mode: str = "xyv") -> np.ndarray:
    """joints [T,J,3] -> [C,T] for Conv1d。"""
    t, j, _ = joints.shape
    xy = joints[..., :2]
    vis = joints[..., 2:3]
    if mode == "xy":
        feat = xy.reshape(t, -1)
    elif mode == "xyv":
        feat = np.concatenate([xy, vis], axis=-1).reshape(t, -1)
    elif mode == "xyvm":
        mask = (vis >= CONF_THRESHOLD).astype(np.float32)
        feat = np.concatenate([xy, vis, mask], axis=-1).reshape(t, -1)
    else:
        raise ValueError(mode)
    if feat.shape[0] != ALIGN_STEPS:
        idx = uniform_sample_indices(feat.shape[0], ALIGN_STEPS)
        feat = feat[idx]
    return feat.T.astype(np.float32)


class SkeletonDataset(Dataset):
    def __init__(self, samples: list[dict], label_key: str = "binary_label", input_mode: str = "xyv"):
        self.samples = samples
        self.label_key = label_key
        self.input_mode = input_mode

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        if "joints" in s:
            joints = s["joints"]
        else:
            joints = s["skeleton"]["joints"]
        x = torch.tensor(joints_to_channels(joints, self.input_mode), dtype=torch.float32)
        if self.label_key == "binary_label":
            y_val = s.get("binary_label_v2", s[self.label_key])
        else:
            y_val = s[self.label_key]
        y = torch.tensor(y_val, dtype=torch.long)
        return x, y


def load_skeleton_pkl(path: Path) -> list[dict]:
    with open(path, "rb") as f:
        return pickle.load(f)
