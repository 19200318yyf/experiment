"""FedAvg / FedPer 多模态模型。"""
from __future__ import annotations

import copy
from typing import Literal

import torch
import torch.nn as nn

from baselines.encoders import IMUEncoder, VideoEncoder


class FusionClassifier(nn.Module):
    def __init__(self, d_hid: int = 128, num_classes: int = 2, mode: str = "concat"):
        super().__init__()
        self.mode = mode
        in_dim = d_hid * 2 if mode == "concat" else d_hid
        self.head = nn.Sequential(
            nn.Linear(in_dim, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, num_classes),
        )

    def forward(self, h_imu: torch.Tensor, h_video: torch.Tensor) -> torch.Tensor:
        if self.mode == "concat":
            z = torch.cat([h_imu, h_video], dim=-1)
        else:
            z = (h_imu + h_video) / 2.0
        return self.head(z)


class AttentionFusion(nn.Module):
    """Two-modality attention pooling used as the FedMultimodal-style fusion head."""

    def __init__(self, d_hid: int = 128, num_classes: int = 2):
        super().__init__()
        self.score = nn.Linear(d_hid, 1)
        self.head = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, num_classes),
        )

    def forward(self, h_imu: torch.Tensor, h_video: torch.Tensor) -> torch.Tensor:
        tokens = torch.stack([h_imu, h_video], dim=1)
        weights = torch.softmax(self.score(tokens), dim=1)
        fused = (tokens * weights).sum(dim=1)
        return self.head(fused)


class FedAvgAttention(nn.Module):
    """FedAvg + attention fusion over IMU and video embeddings."""

    def __init__(self, num_classes: int = 2, d_hid: int = 128):
        super().__init__()
        self.imu_encoder = IMUEncoder(d_hid=d_hid)
        self.video_encoder = VideoEncoder(d_hid=d_hid)
        self.fusion = AttentionFusion(d_hid=d_hid, num_classes=num_classes)

    def forward(self, imu: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        hi = self.imu_encoder.encode_vector(imu)
        hv = self.video_encoder.encode_vector(camera)
        return self.fusion(hi, hv)


class FedAvgMultimodal(nn.Module):
    """全局编码器 + 全局融合分类头。"""

    def __init__(self, num_classes: int = 2, d_hid: int = 128):
        super().__init__()
        self.imu_encoder = IMUEncoder(d_hid=d_hid)
        self.video_encoder = VideoEncoder(d_hid=d_hid)
        self.fusion = FusionClassifier(d_hid=d_hid, num_classes=num_classes)

    def forward(self, imu: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        hi = self.imu_encoder.encode_vector(imu)
        hv = self.video_encoder.encode_vector(camera)
        return self.fusion(hi, hv)

    def encoder_state(self) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in self.imu_encoder.state_dict().items():
            out[f"imu_encoder.{k}"] = v
        for k, v in self.video_encoder.state_dict().items():
            out[f"video_encoder.{k}"] = v
        return out

    def load_encoder_state(self, state: dict[str, torch.Tensor]) -> None:
        imu_sd = {k.replace("imu_encoder.", ""): v for k, v in state.items() if k.startswith("imu_encoder.")}
        vid_sd = {k.replace("video_encoder.", ""): v for k, v in state.items() if k.startswith("video_encoder.")}
        if imu_sd:
            self.imu_encoder.load_state_dict(imu_sd)
        if vid_sd:
            self.video_encoder.load_state_dict(vid_sd)


class FedPerMultimodal(nn.Module):
    """全局编码器 + 本地融合头（FedPer）。"""

    def __init__(self, num_classes: int = 2, d_hid: int = 128):
        super().__init__()
        self.imu_encoder = IMUEncoder(d_hid=d_hid)
        self.video_encoder = VideoEncoder(d_hid=d_hid)
        self.fusion = FusionClassifier(d_hid=d_hid, num_classes=num_classes)

    def forward(self, imu: torch.Tensor, camera: torch.Tensor) -> torch.Tensor:
        hi = self.imu_encoder.encode_vector(imu)
        hv = self.video_encoder.encode_vector(camera)
        return self.fusion(hi, hv)


def split_fedper_state(model: FedPerMultimodal) -> tuple[dict, dict]:
    full = model.state_dict()
    global_sd = {k: v for k, v in full.items() if k.startswith(("imu_encoder.", "video_encoder."))}
    local_sd = {k: v for k, v in full.items() if k.startswith("fusion.")}
    return global_sd, local_sd


def merge_fedper_state(global_sd: dict, local_sd: dict) -> dict:
    out = copy.deepcopy(global_sd)
    out.update(local_sd)
    return out
