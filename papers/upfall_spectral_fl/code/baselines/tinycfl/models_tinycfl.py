"""TinyCFL-adapted-MLP 模型。"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from baselines.encoders import IMUEncoder, VideoEncoder


class GradientReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


class TinyCFLEncoder(nn.Module):
    def __init__(self, input_dim: int = 128, d_hid: int = 64, d_feat: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_feat),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyCFLClassifier(nn.Module):
    def __init__(self, d_feat: int = 64, d_hid: int = 64, num_classes: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_feat, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def class_weights(self) -> torch.Tensor:
        return self.net[-1].weight


class ModalityDifferentiator(nn.Module):
    def __init__(self, d_feat: int = 64, d_mid: int = 32, num_modalities: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_feat, d_mid),
            nn.ReLU(),
            nn.Linear(d_mid, num_modalities),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrozenFrontend(nn.Module):
    def __init__(self, modality: str, d_hid: int = 128):
        super().__init__()
        self.modality = modality
        enc = IMUEncoder(d_hid) if modality == "imu" else VideoEncoder(d_hid)
        self.encoder = enc
        for p in self.encoder.parameters():
            p.requires_grad = False

    def load_pretrained(self, state_dict: dict) -> None:
        self.encoder.load_state_dict(state_dict)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.encoder.encode_vector(x)


class TinyCFLModalityStack(nn.Module):
    def __init__(self, modality: str, num_classes: int = 2, input_dim: int = 128):
        super().__init__()
        self.modality = modality
        self.modality_id = 0 if modality == "imu" else 1
        self.frontend = FrozenFrontend(modality, d_hid=input_dim)
        self.e_com = TinyCFLEncoder(input_dim)
        self.e_ex = TinyCFLEncoder(input_dim)
        self.c_ex_modality = TinyCFLClassifier(num_classes=num_classes)

    def forward_features(self, x: torch.Tensor):
        h = self.frontend.encode(x)
        return h, self.e_com(h), self.e_ex(h)

    def forward(self, x, c_com, d_diff, grl_lambda: float = 1.0):
        _, z_com, z_ex = self.forward_features(x)
        logits_com = c_com(z_com)
        logits_ex = self.c_ex_modality(z_ex)
        logits_mod_ex = d_diff(z_ex)
        logits_mod_com = d_diff(GradientReverseFn.apply(z_com, grl_lambda))
        return {
            "z_com": z_com,
            "z_ex": z_ex,
            "logits_com": logits_com,
            "logits_ex": logits_ex,
            "logits_mod_ex": logits_mod_ex,
            "logits_mod_com": logits_mod_com,
        }


class TinyCFLGlobal(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.c_com = TinyCFLClassifier(num_classes=num_classes)
        self.d_diff = ModalityDifferentiator()


def stack_state_without_frontend(stack: TinyCFLModalityStack) -> dict:
    sd = stack.state_dict()
    return {k: v for k, v in sd.items() if not k.startswith("frontend.")}
