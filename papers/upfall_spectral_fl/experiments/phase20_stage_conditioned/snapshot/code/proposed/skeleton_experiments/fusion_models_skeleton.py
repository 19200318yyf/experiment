"""骨架 + IMU 融合模型（S0–S4）。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fusion_models import (
    A1GateCore,
    Conv1dEncoder,
    _build_classifier,
    align_to_steps,
    segment_pool_features,
    split_segments,
)
from skeleton_experiments.skeleton_signals import build_skeleton_freq_gate_features

JOINT_FEAT_DIM = 33 * 2  # MediaPipe 33 关节，仅 xy
ENGINEERED_DIM = 6


S_VARIANTS = frozenset({"S0IMU", "S1SK", "S2CAT", "S3GATE", "S4FGATE"})
S_USES_SKELETON_MASK = frozenset({"S2CAT", "S3GATE", "S4FGATE"})


class SkeletonEncoder(nn.Module):
    """关节坐标展开 → Linear → GRU。"""

    def __init__(self, d_hid: int = 128, align_steps: int = 32, input_dim: int = JOINT_FEAT_DIM):
        super().__init__()
        self.align_steps = align_steps
        self.proj = nn.Linear(input_dim, d_hid)
        self.rnn = nn.GRU(d_hid, d_hid, batch_first=True)
        self.norm = nn.LayerNorm(d_hid)

    def encode(self, joints: torch.Tensor) -> torch.Tensor:
        xy = joints[..., :2].reshape(joints.shape[0], joints.shape[1], -1)
        seq, _ = self.rnn(self.proj(xy.float()))
        return align_to_steps(self.norm(seq), self.align_steps)


class IMUEncoder(nn.Module):
    def __init__(self, d_hid: int = 128, align_steps: int = 32, n_filters: int = 32):
        super().__init__()
        self.align_steps = align_steps
        self.conv = Conv1dEncoder(6, n_filters)
        self.rnn = nn.GRU(n_filters * 4, d_hid, batch_first=True)
        self.norm = nn.LayerNorm(d_hid)

    def encode(self, imu: torch.Tensor) -> torch.Tensor:
        seq, _ = self.rnn(self.conv(imu))
        return align_to_steps(self.norm(seq), self.align_steps)


def apply_skeleton_mask(features: torch.Tensor, skeleton_mask: torch.Tensor | None) -> torch.Tensor:
    if skeleton_mask is None:
        return features
    return features * skeleton_mask.view(-1, 1, 1).to(dtype=features.dtype, device=features.device)


class S0IMUFusion(nn.Module):
    """仅 Belt IMU。"""

    def __init__(self, num_classes: int, d_hid: int = 128, num_segments: int = 4, align_steps: int = 32):
        super().__init__()
        self.num_segments = num_segments
        self.encoder = IMUEncoder(d_hid, align_steps)
        self.classifier = _build_classifier(num_classes, d_hid, "linear")

    def forward(self, imu, skeleton, collect_stats=False, skeleton_mask=None):
        m = self.encoder.encode(imu)
        m_pool = segment_pool_features(m, self.num_segments)
        return self.classifier(m_pool.mean(dim=1))


class S1SkeletonFusion(nn.Module):
    """仅骨架。"""

    def __init__(self, num_classes: int, d_hid: int = 128, num_segments: int = 4, align_steps: int = 32):
        super().__init__()
        self.num_segments = num_segments
        self.encoder = SkeletonEncoder(d_hid, align_steps)
        self.classifier = _build_classifier(num_classes, d_hid, "linear")

    def forward(self, imu, skeleton, collect_stats=False, skeleton_mask=None):
        s = self.encoder.encode(skeleton)
        s = apply_skeleton_mask(s, skeleton_mask)
        s_pool = segment_pool_features(s, self.num_segments)
        return self.classifier(s_pool.mean(dim=1))


class S2LateConcatFusion(nn.Module):
    """IMU + 骨架末端拼接。"""

    def __init__(self, num_classes: int, d_hid: int = 128, num_segments: int = 4, align_steps: int = 32):
        super().__init__()
        self.num_segments = num_segments
        self.imu_encoder = IMUEncoder(d_hid, align_steps)
        self.sk_encoder = SkeletonEncoder(d_hid, align_steps)
        self.classifier = nn.Linear(d_hid * 2, num_classes)

    def forward(self, imu, skeleton, collect_stats=False, skeleton_mask=None):
        m = self.imu_encoder.encode(imu)
        s = self.sk_encoder.encode(skeleton)
        s = apply_skeleton_mask(s, skeleton_mask)
        m_pool = segment_pool_features(m, self.num_segments).mean(dim=1)
        s_pool = segment_pool_features(s, self.num_segments).mean(dim=1)
        return self.classifier(torch.cat([m_pool, s_pool], dim=-1))


class SkeletonSharedFusionBase(nn.Module):
    """S3/S4 共享编码与分段池化。"""

    def __init__(self, num_classes: int, d_hid: int = 128, num_segments: int = 4, align_steps: int = 32):
        super().__init__()
        self.num_segments = num_segments
        self.d_hid = d_hid
        self.align_steps = align_steps
        self.imu_encoder = IMUEncoder(d_hid, align_steps)
        self.sk_encoder = SkeletonEncoder(d_hid, align_steps)
        self.classifier = _build_classifier(num_classes, d_hid, "linear")

    def encode_segments(self, imu, skeleton, skeleton_mask=None):
        m = self.imu_encoder.encode(imu)
        s = self.sk_encoder.encode(skeleton)
        s = apply_skeleton_mask(s, skeleton_mask)
        m_seg = split_segments(m, self.num_segments)
        s_seg = split_segments(s, self.num_segments)
        return s_seg, m_seg, s_seg.mean(dim=2), m_seg.mean(dim=2)

    def classify(self, z: torch.Tensor) -> torch.Tensor:
        return self.classifier(z.mean(dim=1))


class S3IMUPrimaryGateFusion(SkeletonSharedFusionBase):
    """z = m + gate × s（IMU 主导）。"""

    def __init__(self, num_classes: int, d_hid: int = 128, num_segments: int = 4, align_steps: int = 32):
        super().__init__(num_classes, d_hid, num_segments, align_steps)
        self.gate_core = A1GateCore(d_hid, primary="imu")

    def forward(self, imu, skeleton, collect_stats=False, skeleton_mask=None):
        _, _, s_pool, m_pool = self.encode_segments(imu, skeleton, skeleton_mask=skeleton_mask)
        if collect_stats:
            z, stats = self.gate_core(s_pool, m_pool, collect_stats=True)
            return self.classify(z), stats
        z = self.gate_core(s_pool, m_pool)
        return self.classify(z)


class S4FreqGateFusion(SkeletonSharedFusionBase):
    """IMU 主导时域门控 + 骨架/IMU 频域一致性调节。

    z = m + g_time × q_freq × s
    """

    FREQ_FEAT_DIM = 10

    def __init__(self, num_classes: int, d_hid: int = 128, num_segments: int = 4, align_steps: int = 32):
        super().__init__(num_classes, d_hid, num_segments, align_steps)
        self.time_gate = nn.Sequential(
            nn.Linear(d_hid * 4, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )
        self.freq_gate = nn.Sequential(
            nn.Linear(self.FREQ_FEAT_DIM, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )
        nn.init.constant_(self.freq_gate[-1].bias, 2.0)

    def _fuse(self, s_pool, m_pool, imu, engineered, skeleton_mask=None, collect_stats=False):
        x = torch.cat([s_pool, m_pool, s_pool * m_pool, torch.abs(s_pool - m_pool)], dim=-1)
        g_time = torch.sigmoid(self.time_gate(x))
        freq_feat = build_skeleton_freq_gate_features(
            imu, engineered, self.num_segments, skeleton_mask=skeleton_mask
        )
        q_raw = torch.sigmoid(self.freq_gate(freq_feat))
        if skeleton_mask is None:
            avail = torch.ones(s_pool.shape[0], 1, 1, device=s_pool.device, dtype=s_pool.dtype)
        else:
            avail = skeleton_mask.view(-1, 1, 1).to(device=s_pool.device, dtype=s_pool.dtype)
        q_freq = q_raw * avail
        z = m_pool + g_time * q_freq * s_pool
        if not collect_stats:
            return z
        return z, {
            "fusion_primary": "imu",
            "gate_mean": g_time.mean().item(),
            "q_freq_mean": q_freq.mean().item(),
            "skeleton_availability_mean": avail.mean().item(),
        }

    def forward(self, imu, skeleton, engineered=None, collect_stats=False, skeleton_mask=None):
        _, _, s_pool, m_pool = self.encode_segments(imu, skeleton, skeleton_mask=skeleton_mask)
        if engineered is None:
            raise ValueError("S4FGATE 需要 engineered 骨架运动信号")
        if collect_stats:
            z, stats = self._fuse(
                s_pool, m_pool, imu, engineered, skeleton_mask=skeleton_mask, collect_stats=True
            )
            return self.classify(z), stats
        z = self._fuse(s_pool, m_pool, imu, engineered, skeleton_mask=skeleton_mask)
        return self.classify(z)

    def forward_with_engineered(
        self, imu, skeleton, engineered, collect_stats=False, skeleton_mask=None
    ):
        return self.forward(
            imu, skeleton, engineered=engineered,
            collect_stats=collect_stats, skeleton_mask=skeleton_mask,
        )


class SkeletonModelAdapter(nn.Module):
    """统一前向接口，S4 需要 engineered 信号。"""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core
        self.needs_engineered = isinstance(core, S4FreqGateFusion)

    def forward(self, x, skeleton_mask: torch.Tensor | None = None):
        imu, joints, engineered = x
        if self.needs_engineered:
            return self.core.forward_with_engineered(
                imu, joints, engineered, skeleton_mask=skeleton_mask
            )
        return self.core(imu, joints, skeleton_mask=skeleton_mask)


def build_skeleton_model(variant: str, num_classes: int) -> nn.Module:
    builders = {
        "S0IMU": S0IMUFusion,
        "S1SK": S1SkeletonFusion,
        "S2CAT": S2LateConcatFusion,
        "S3GATE": S3IMUPrimaryGateFusion,
        "S4FGATE": S4FreqGateFusion,
    }
    if variant not in builders:
        raise ValueError(f"未知骨架变体: {variant}")
    return builders[variant](num_classes)
