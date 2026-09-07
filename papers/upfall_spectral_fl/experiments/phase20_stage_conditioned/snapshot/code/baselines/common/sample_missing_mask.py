"""样本级视觉缺失掩码。"""
from __future__ import annotations

import random
from typing import Any


def apply_sample_visual_missing(
    samples: list[dict[str, Any]],
    missing_rate: float,
    seed: int = 42,
    only_full_modality_clients: bool = True,
    client_modalities: dict[int, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """
    在完整模态客户端的样本中随机将 camera 置零（模拟视觉缺失）。
    返回带 video_missing 标记的样本副本。
    """
    if missing_rate <= 0:
        return samples
    rng = random.Random(seed)
    out = []
    for s in samples:
        sc = dict(s)
        cid = sc["client_id"]
        if only_full_modality_clients and client_modalities is not None:
            mods = client_modalities.get(cid, ["imu", "video"])
            if "video" not in mods or len(mods) < 2:
                out.append(sc)
                continue
        if rng.random() < missing_rate:
            import numpy as np
            sc["camera"] = np.zeros_like(sc["camera"])
            sc["video_missing"] = True
        else:
            sc["video_missing"] = False
        out.append(sc)
    return out
