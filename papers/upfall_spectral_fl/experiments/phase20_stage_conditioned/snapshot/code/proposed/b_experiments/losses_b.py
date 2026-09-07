"""B 系列辅助损失：视频→IMU 蒸馏与跨模态原型对齐。"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def video_to_imu_distill_loss(
    u: torch.Tensor,
    v: torch.Tensor,
    video_mask: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    """对称 InfoNCE：仅在视频可用样本上计算。"""
    avail = video_mask > 0.5
    if avail.sum().item() < 2:
        return u.new_zeros(())
    u_a = u[avail]
    v_a = v[avail]
    sim = u_a @ v_a.T / temperature
    labels = torch.arange(u_a.size(0), device=u.device)
    return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))


def _valid_proto_mask(prototypes: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """原型范数大于零视为该类别已有有效全局原型。"""
    return prototypes[labels].norm(dim=-1) > 1e-6


def class_prototype_loss(
    feat: torch.Tensor,
    labels: torch.Tensor,
    prototypes: torch.Tensor,
) -> torch.Tensor:
    """同类特征靠近全局原型（余弦距离）。"""
    valid = _valid_proto_mask(prototypes, labels)
    if valid.sum().item() == 0:
        return feat.new_zeros(())
    target = prototypes[labels][valid]
    return (1.0 - F.cosine_similarity(feat[valid], target, dim=-1)).mean()


def cross_modal_prototype_loss(
    imu_feat: torch.Tensor,
    labels: torch.Tensor,
    video_prototypes: torch.Tensor,
) -> torch.Tensor:
    """IMU 特征对齐全局视频类别原型（视频缺失时仍可用）。"""
    return class_prototype_loss(imu_feat, labels, video_prototypes)


def _prototype_losses(
    out: dict[str, torch.Tensor],
    y: torch.Tensor,
    video_mask: torch.Tensor,
    global_prototypes: dict[str, torch.Tensor],
    *,
    lambda_proto_imu: float,
    lambda_proto_video: float,
    lambda_cross_modal: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """原型约束：video 原型仅对视频可用样本计算。"""
    parts: dict[str, float] = {}
    l_pi = class_prototype_loss(out["m_feat"], y, global_prototypes["imu"])
    parts["proto_imu"] = l_pi.item()

    avail = video_mask > 0.5
    if avail.sum().item() > 0:
        l_pv = class_prototype_loss(
            out["r_feat"][avail], y[avail], global_prototypes["video"]
        )
    else:
        l_pv = out["m_feat"].new_zeros(())
    parts["proto_video"] = l_pv.item()

    l_cross = cross_modal_prototype_loss(out["m_feat"], y, global_prototypes["video"])
    parts["cross_modal"] = l_cross.item()

    total = (
        lambda_proto_imu * l_pi
        + lambda_proto_video * l_pv
        + lambda_cross_modal * l_cross
    )
    return total, parts


def compute_b_train_loss(
    out: dict[str, torch.Tensor],
    y: torch.Tensor,
    video_mask: torch.Tensor,
    *,
    mode: str,
    lambda_imu: float = 0.3,
    lambda_distill: float = 0.5,
    lambda_proto_imu: float = 0.1,
    lambda_proto_video: float = 0.1,
    lambda_cross_modal: float = 0.2,
    global_prototypes: dict[str, torch.Tensor] | None = None,
    distill_temperature: float = 0.07,
) -> tuple[torch.Tensor, dict[str, float]]:
    """汇总 B 系列训练损失。"""
    loss = F.cross_entropy(out["fusion_logits"], y)
    parts: dict[str, float] = {"fusion_cls": loss.item()}

    if mode in ("B1", "B2"):
        l_imu = F.cross_entropy(out["imu_logits"], y)
        loss = loss + lambda_imu * l_imu
        parts["imu_cls"] = l_imu.item()

        l_dist = video_to_imu_distill_loss(
            out["u"], out["v"], video_mask, temperature=distill_temperature
        )
        if l_dist.item() > 0:
            loss = loss + lambda_distill * l_dist
        parts["distill"] = l_dist.item()

    if mode in ("B2", "B2P") and global_prototypes is not None:
        l_proto, proto_parts = _prototype_losses(
            out,
            y,
            video_mask,
            global_prototypes,
            lambda_proto_imu=lambda_proto_imu,
            lambda_proto_video=lambda_proto_video,
            lambda_cross_modal=lambda_cross_modal,
        )
        loss = loss + l_proto
        parts.update(proto_parts)

    return loss, parts
