"""TinyCFL 模态感知 FedAvg 聚合。"""
from __future__ import annotations

import copy

import torch

GLOBAL_PREFIXES = ("c_com.", "d_diff.")


def is_global_key(key: str) -> bool:
    return any(key.startswith(p) for p in GLOBAL_PREFIXES)


def split_global_local(sd: dict) -> tuple[dict, dict]:
    g, loc = {}, {}
    for k, v in sd.items():
        (g if is_global_key(k) else loc)[k] = v
    return g, loc


def weighted_avg(updates: list[dict], counts: list[int]) -> dict:
    if not updates:
        return {}
    wsum = float(sum(counts))
    weights = [c / wsum for c in counts]
    out = {k: torch.zeros_like(updates[0][k], dtype=torch.float32) for k in updates[0]}
    for sd, w in zip(updates, weights):
        for k in out:
            out[k] += sd[k].float() * w
    ref = updates[0]
    return {k: out[k].to(dtype=ref[k].dtype) for k in out}


def merge_global_into(base: dict, global_part: dict) -> dict:
    merged = copy.deepcopy(base)
    merged.update(global_part)
    return merged


def aggregate_round(
    global_sd: dict,
    imu_local_sd: dict,
    video_local_sd: dict,
    imu_updates: list[dict],
    video_updates: list[dict],
    imu_counts: list[int],
    video_counts: list[int],
) -> tuple[dict, dict, dict]:
    global_parts, all_counts = [], []
    for sd, c in zip(imu_updates + video_updates, imu_counts + video_counts):
        g, _ = split_global_local(sd)
        global_parts.append(g)
        all_counts.append(c)
    new_global_part = weighted_avg(global_parts, all_counts) if global_parts else {}
    new_global = merge_global_into(global_sd, new_global_part)

    imu_locals = [split_global_local(u)[1] for u in imu_updates]
    video_locals = [split_global_local(u)[1] for u in video_updates]
    new_imu = weighted_avg(imu_locals, imu_counts) if imu_locals else imu_local_sd
    new_video = weighted_avg(video_locals, video_counts) if video_locals else video_local_sd
    return new_global, new_imu, new_video
