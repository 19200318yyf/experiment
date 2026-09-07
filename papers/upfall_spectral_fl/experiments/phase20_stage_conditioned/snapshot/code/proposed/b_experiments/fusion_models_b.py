"""B 系列融合模型：基于 A1L-I-MD，增加蒸馏投影头与 IMU 辅助分类头。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_CODE_DIR = Path(__file__).resolve().parent.parent
if str(_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_DIR))

from fusion_models import TemporalGateFusion

B_VARIANTS = frozenset({"B0MD", "B1MD", "B2MD", "B2PMD"})
B_BASE = {"B0MD": "B0", "B1MD": "B1", "B2MD": "B2", "B2PMD": "B2P"}


class DistillTemporalGateFusion(TemporalGateFusion):
    """B1/B2：A1L-I-MD + 视频→IMU 对比蒸馏 + IMU 辅助分类头。"""

    PROJ_DIM = 64

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = 4,
        align_steps: int = 32,
    ):
        super().__init__(
            num_classes,
            d_hid=d_hid,
            num_segments=num_segments,
            align_steps=align_steps,
            head_type="linear",
            primary="imu",
        )
        self.proj_imu = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, self.PROJ_DIM),
        )
        self.proj_video = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, self.PROJ_DIM),
        )
        self.imu_classifier = nn.Linear(d_hid, num_classes)

    def forward(
        self,
        imu,
        camera,
        collect_stats: bool = False,
        video_mask: torch.Tensor | None = None,
    ):
        """推理路径：与 A1L-I 完全一致，仅返回融合分类 logits。"""
        _, _, r_pool, m_pool = self.encode_segments(imu, camera, video_mask=video_mask)
        if collect_stats:
            z, gate_stats = self.forward_gate(r_pool, m_pool, collect_stats=True)
            return self.classify(z), gate_stats
        z = self.forward_gate(r_pool, m_pool)
        return self.classify(z)

    def forward_train(
        self,
        imu: torch.Tensor,
        camera: torch.Tensor,
        video_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """训练路径：返回融合/IMU 分类 logits 及蒸馏与原型对齐用特征。"""
        _, _, r_pool, m_pool = self.encode_segments(imu, camera, video_mask=video_mask)
        z = self.forward_gate(r_pool, m_pool)
        m_global = m_pool.mean(dim=1)
        r_global = r_pool.mean(dim=1)
        z_global = z.mean(dim=1)
        return {
            "fusion_logits": self.classify(z),
            "imu_logits": self.imu_classifier(m_global),
            "u": F.normalize(self.proj_imu(m_global), dim=-1),
            "v": F.normalize(self.proj_video(r_global), dim=-1),
            "m_feat": m_global,
            "r_feat": r_global,
            "z_feat": z_global,
        }


def build_b_model(variant: str, num_classes: int) -> nn.Module:
    """构建 B 系列模型。

    B0/B2P：与 A1L-I 结构相同（推理无额外头）
    B1/B2：增加蒸馏投影头与 IMU 辅助分类头
    """
    base = B_BASE.get(variant, variant)
    if base in ("B0", "B2P"):
        return TemporalGateFusion(num_classes, head_type="linear", primary="imu")
    if base in ("B1", "B2"):
        return DistillTemporalGateFusion(num_classes)
    raise ValueError(f"未知 B 系列变体: {variant}")
