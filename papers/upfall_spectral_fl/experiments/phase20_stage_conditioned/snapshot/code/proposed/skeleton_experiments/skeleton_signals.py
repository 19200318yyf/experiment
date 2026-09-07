"""骨架与 IMU 对应的运动能量信号（供频域门控使用）。"""
from __future__ import annotations

import torch

from fusion_models import (
    align_to_steps,
    imu_motion_energy,
    segment_frequency_coherence,
    split_segments,
)


def skeleton_motion_energy(engineered: torch.Tensor) -> torch.Tensor:
    """由工程化骨架信号构造运动强度 [B,T]。

    engineered: [B,T,6] = hip_speed, hip_vertical_speed, torso_angle,
                          torso_angular_speed, body_scale_change, knee_ankle_speed
    """
    hip_speed = engineered[..., 0]
    hip_vertical = engineered[..., 1].abs()
    torso_angular = engineered[..., 3].abs()
    limb_speed = engineered[..., 5]
    return hip_speed + hip_vertical + torso_angular + limb_speed


def build_skeleton_freq_gate_features(
    imu: torch.Tensor,
    engineered: torch.Tensor,
    num_segments: int = 4,
    skeleton_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """IMU 与骨架运动能量的段内频域一致性特征 → [B,N,10]。"""
    e_imu = imu_motion_energy(imu)
    e_sk = skeleton_motion_energy(engineered)
    if skeleton_mask is not None:
        e_sk = e_sk * skeleton_mask.view(-1, 1).to(device=e_sk.device, dtype=e_sk.dtype)
    return segment_frequency_coherence(e_imu, e_sk, num_segments=num_segments, eps=eps)


def imu_acc_gyro_magnitude(imu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """加速度模长与角速度模长 [B,T]。"""
    acc = imu[..., :3].float()
    gyro = imu[..., 3:6].float()
    return acc.norm(dim=-1), gyro.norm(dim=-1)
