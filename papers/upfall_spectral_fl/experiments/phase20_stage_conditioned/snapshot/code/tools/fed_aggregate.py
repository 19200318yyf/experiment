"""联邦聚合工具：正确 FedAvg 权重 + 完整 state_dict（含 BN buffer）。"""
from __future__ import annotations

import statistics as st

import torch
from torch import nn


def assert_weights_sum_to_one(weights: list[float], tol: float = 1e-6) -> None:
    total = sum(weights)
    if abs(total - 1.0) > tol:
        raise AssertionError(f"聚合权重和应为 1.0，实际为 {total}")


def fedavg_weights(sample_counts: list[int]) -> list[float]:
    total = sum(sample_counts)
    weights = [ns / total for ns in sample_counts]
    assert_weights_sum_to_one(weights)
    return weights


def fedavg_aggregate(
    global_model: nn.Module,
    local_models: list[nn.Module],
    sample_counts: list[int],
) -> list[float]:
    """标准 FedAvg，返回本轮权重列表。"""
    if len(local_models) != len(sample_counts) or not local_models:
        raise ValueError("local_models 与 sample_counts 长度须一致且非空")

    weights = fedavg_weights(sample_counts)
    global_state = global_model.state_dict()
    keys = global_state.keys()
    avg_state = {k: torch.zeros_like(global_state[k], dtype=torch.float32) for k in keys}

    for local_model, w in zip(local_models, weights):
        local_state = local_model.state_dict()
        for k in keys:
            avg_state[k] += local_state[k].float() * w

    new_state = {}
    for k, v in global_state.items():
        if v.dtype.is_floating_point:
            new_state[k] = avg_state[k].to(dtype=v.dtype)
        else:
            new_state[k] = avg_state[k].round().to(dtype=v.dtype)
    global_model.load_state_dict(new_state)
    return weights


def compute_client_update_norms(global_model: nn.Module, local_models: list[nn.Module]) -> dict[str, float]:
    """本地模型相对全局模型的 L2 更新范数统计。"""
    global_state = global_model.state_dict()
    norms = []
    for local in local_models:
        local_state = local.state_dict()
        sq = 0.0
        for k in global_state:
            diff = local_state[k].float() - global_state[k].float()
            sq += diff.pow(2).sum().item()
        norms.append(sq ** 0.5)
    if not norms:
        return {"update_norm_mean": 0.0, "update_norm_std": 0.0, "update_norm_max": 0.0}
    return {
        "update_norm_mean": float(st.mean(norms)),
        "update_norm_std": float(st.pstdev(norms)) if len(norms) > 1 else 0.0,
        "update_norm_max": float(max(norms)),
    }


def compute_weighted_delta(
    global_model: nn.Module,
    local_model: nn.Module,
    weight: float,
    delta_accum: dict[str, torch.Tensor],
) -> None:
    global_state = global_model.state_dict()
    local_state = local_model.state_dict()
    for k in global_state.keys():
        delta_accum[k] += (local_state[k].float() - global_state[k].float()) * weight


def apply_delta(global_model: nn.Module, delta_accum: dict[str, torch.Tensor]) -> None:
    state = global_model.state_dict()
    new_state = {}
    for k, v in state.items():
        new_state[k] = (v.float() + delta_accum[k]).to(dtype=v.dtype)
    global_model.load_state_dict(new_state)
