"""联邦跨模态类别原型：本地计算与服务端聚合。"""
from __future__ import annotations

import torch


def extract_gate_features(core, imu, camera, video_mask=None) -> dict[str, torch.Tensor]:
    """从 TemporalGateFusion 提取训练用特征（B0/B2P，无蒸馏头）。"""
    _, _, r_pool, m_pool = core.encode_segments(imu, camera, video_mask=video_mask)
    z = core.forward_gate(r_pool, m_pool)
    m_global = m_pool.mean(dim=1)
    r_global = r_pool.mean(dim=1)
    return {
        "fusion_logits": core.classify(z),
        "m_feat": m_global,
        "r_feat": r_global,
        "z_feat": z.mean(dim=1),
    }


def empty_prototypes(num_classes: int, d_hid: int, device: torch.device) -> dict[str, torch.Tensor]:
    shape = (num_classes, d_hid)
    return {
        "imu": torch.zeros(shape, device=device),
        "video": torch.zeros(shape, device=device),
        "fused": torch.zeros(shape, device=device),
        "counts": torch.zeros(num_classes, device=device),
    }


@torch.no_grad()
def compute_local_prototype_sums(
    core,
    loader,
    device: torch.device,
    num_classes: int,
    d_hid: int = 128,
    use_distill_path: bool = True,
) -> dict[str, torch.Tensor]:
    """遍历本地数据，累计各类别 IMU/Video/Fusion 特征和与计数。"""
    sums = {
        "imu": torch.zeros(num_classes, d_hid, device=device),
        "video": torch.zeros(num_classes, d_hid, device=device),
        "fused": torch.zeros(num_classes, d_hid, device=device),
    }
    counts = torch.zeros(num_classes, device=device)
    core.eval()
    for batch_x, y, _event_ids in loader:
        imu, camera = batch_x[0].to(device), batch_x[1].to(device)
        y = y.to(device)
        if use_distill_path and hasattr(core, "forward_train"):
            out = core.forward_train(imu, camera, video_mask=None)
            m_feat, r_feat, z_feat = out["m_feat"], out["r_feat"], out["z_feat"]
        else:
            _, _, r_pool, m_pool = core.encode_segments(imu, camera, video_mask=None)
            z = core.forward_gate(r_pool, m_pool)
            m_feat = m_pool.mean(dim=1)
            r_feat = r_pool.mean(dim=1)
            z_feat = z.mean(dim=1)
        for i in range(y.size(0)):
            c = int(y[i].item())
            counts[c] += 1.0
            sums["imu"][c] += m_feat[i]
            sums["video"][c] += r_feat[i]
            sums["fused"][c] += z_feat[i]
    return {**sums, "counts": counts}


def aggregate_prototype_sums(
    local_list: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """按类别计数加权聚合多客户端原型和。"""
    if not local_list:
        raise ValueError("local_list 不能为空")
    keys = ("imu", "video", "fused", "counts")
    agg = {k: torch.zeros_like(local_list[0][k]) for k in keys}
    for item in local_list:
        for k in keys:
            agg[k] += item[k].to(agg[k].device)
    num_classes = agg["counts"].shape[0]
    d_hid = agg["imu"].shape[1]
    denom = agg["counts"].clamp(min=1.0).unsqueeze(-1)
    return {
        "imu": agg["imu"] / denom,
        "video": agg["video"] / denom,
        "fused": agg["fused"] / denom,
        "counts": agg["counts"],
        "num_classes": torch.tensor(num_classes),
        "d_hid": torch.tensor(d_hid),
    }
