"""IMU / Video 模态编码器（复用 fusion_models 逻辑）。"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

_PROPOSED = Path(__file__).resolve().parents[1] / "proposed"
if str(_PROPOSED) not in sys.path:
    sys.path.insert(0, str(_PROPOSED))

from fusion_models import Conv1dEncoder, align_to_steps  # noqa: E402


class IMUEncoder(nn.Module):
    def __init__(self, d_hid: int = 128, align_steps: int = 32, n_filters: int = 32):
        super().__init__()
        self.align_steps = align_steps
        self.conv = Conv1dEncoder(6, n_filters)
        self.rnn = nn.GRU(n_filters * 4, d_hid, batch_first=True)
        self.norm = nn.LayerNorm(d_hid)

    def forward(self, imu: torch.Tensor) -> torch.Tensor:
        seq, _ = self.rnn(self.conv(imu))
        return align_to_steps(self.norm(seq), self.align_steps)

    def encode_vector(self, imu: torch.Tensor) -> torch.Tensor:
        return self.forward(imu).mean(dim=1)


class VideoEncoder(nn.Module):
    def __init__(self, d_hid: int = 128, align_steps: int = 32):
        super().__init__()
        self.align_steps = align_steps
        self.proj = nn.Linear(1280, d_hid)
        self.rnn = nn.GRU(d_hid, d_hid, batch_first=True)
        self.norm = nn.LayerNorm(d_hid)

    def forward(self, camera: torch.Tensor) -> torch.Tensor:
        seq, _ = self.rnn(self.proj(camera.float()))
        return align_to_steps(self.norm(seq), self.align_steps)

    def encode_vector(self, camera: torch.Tensor) -> torch.Tensor:
        return self.forward(camera).mean(dim=1)
