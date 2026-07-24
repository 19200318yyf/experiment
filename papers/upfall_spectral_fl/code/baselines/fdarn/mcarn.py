"""MCARN-adapted 可选增量模块（FDARN 稳定后启用）。"""
from __future__ import annotations

import torch
import torch.nn as nn


class RelationCalibration(nn.Module):
    """全局-局部关系校准层。"""

    def __init__(self, d_hid: int = 128):
        super().__init__()
        self.cal = nn.Linear(d_hid * 2, d_hid)

    def forward(self, shared: torch.Tensor, private: torch.Tensor) -> torch.Tensor:
        return self.cal(torch.cat([shared, private], dim=-1))


class ModalityAwareAggregator:
    """模态感知聚合权重（按模态样本数加权）。"""

    @staticmethod
    def weights(imu_count: int, video_count: int) -> tuple[float, float]:
        total = imu_count + video_count
        if total == 0:
            return 0.5, 0.5
        return imu_count / total, video_count / total


def collaborative_loss(shared: torch.Tensor, private: torch.Tensor) -> torch.Tensor:
    """模态协作损失：鼓励共享与私有互补。"""
    s = torch.nn.functional.normalize(shared, dim=-1)
    p = torch.nn.functional.normalize(private, dim=-1)
    return -torch.abs(s - p).mean()
