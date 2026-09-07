"""TCNTE-MP-32 网络（适配 MediaPipe 33 关节 × 32 帧）。"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size, stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1, self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    def __init__(self, num_inputs: int, num_channels=None, kernel_size: int = 3, dropout: float = 0.2):
        super().__init__()
        if num_channels is None:
            num_channels = [8, 16, 32]
        layers = []
        for i, out_ch in enumerate(num_channels):
            in_ch = num_inputs if i == 0 else num_channels[i - 1]
            dilation = 2 ** i
            padding = (kernel_size - 1) * dilation
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, 1, dilation, padding, dropout))
        self.network = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.network:
            x = block(x)
        return x


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 32):
        super().__init__()
        self.encoding = nn.Parameter(torch.zeros(max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len, batch_size, _ = x.size()
        return x + self.encoding[:seq_len].unsqueeze(1).expand(-1, batch_size, -1)


class TCNClassifier(nn.Module):
    def __init__(self, num_inputs: int = 99, num_classes: int = 2):
        super().__init__()
        self.tcn = TemporalConvNet(num_inputs)
        self.fc = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.tcn(x)
        ctx = h.mean(dim=2)
        return self.fc(ctx)


class TransformerClassifier(nn.Module):
    def __init__(self, num_inputs: int = 99, d_model: int = 32, num_classes: int = 2, max_len: int = 32):
        super().__init__()
        self.proj = nn.Conv1d(num_inputs, d_model, kernel_size=1)
        self.pos = PositionalEncoding(d_model, max_len)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.pos(h.permute(2, 0, 1))
        h = self.encoder(h)
        ctx = h.mean(dim=0)
        return self.fc(ctx)


class TCNTransformer(nn.Module):
    def __init__(self, num_inputs: int = 99, d_model: int = 32, num_classes: int = 2, max_len: int = 32):
        super().__init__()
        self.tcn = TemporalConvNet(num_inputs)
        self.pos = PositionalEncoding(d_model, max_len)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=False)
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor, return_features: bool = False):
        h = self.tcn(x)
        h = self.pos(h.permute(2, 0, 1))
        h = self.encoder(h)
        ctx = h.mean(dim=0)
        if return_features:
            return ctx
        return self.fc(ctx)


def build_tcnte_model(variant: str, num_inputs: int, num_classes: int = 2) -> nn.Module:
    v = variant.lower()
    if v in ("tcn", "tcn_xy", "tcn_xyv"):
        return TCNClassifier(num_inputs, num_classes)
    if v in ("transformer", "te"):
        return TransformerClassifier(num_inputs, num_classes=num_classes)
    if v in ("tcnte", "tcnte_xyv", "tcnte_xy"):
        return TCNTransformer(num_inputs, num_classes=num_classes)
    raise ValueError(f"未知 TCNTE 变体: {variant}")
