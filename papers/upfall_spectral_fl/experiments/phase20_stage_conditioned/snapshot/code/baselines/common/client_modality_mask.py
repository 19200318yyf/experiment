"""客户端级模态分布配置。"""
from __future__ import annotations

import random
from typing import Literal

ModalityName = Literal["imu", "video"]


def assign_client_modalities(
    num_clients: int,
    ratio_full: float = 0.4,
    ratio_imu_only: float = 0.3,
    ratio_video_only: float = 0.3,
    seed: int = 42,
) -> dict[int, list[ModalityName]]:
    """
    为每个 client_id 分配可用模态列表。
    默认：40% IMU+Video, 30% IMU-only, 30% Video-only。
    """
    assert abs(ratio_full + ratio_imu_only + ratio_video_only - 1.0) < 1e-6
    rng = random.Random(seed)
    ids = list(range(num_clients))
    rng.shuffle(ids)
    n_full = int(round(num_clients * ratio_full))
    n_imu = int(round(num_clients * ratio_imu_only))
    n_video = num_clients - n_full - n_imu
    out: dict[int, list[ModalityName]] = {}
    idx = 0
    for i in range(n_full):
        out[ids[idx]] = ["imu", "video"]
        idx += 1
    for i in range(n_imu):
        out[ids[idx]] = ["imu"]
        idx += 1
    for i in range(n_video):
        out[ids[idx]] = ["video"]
        idx += 1
    return out
