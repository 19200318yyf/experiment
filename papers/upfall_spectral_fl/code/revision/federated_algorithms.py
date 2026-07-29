"""Small, testable building blocks for FedProx and SCAFFOLD."""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn


TensorMap = Mapping[str, torch.Tensor]


def normalized_weights(sample_counts: Sequence[int]) -> list[float]:
    if not sample_counts or any(int(v) <= 0 for v in sample_counts):
        raise ValueError("sample counts must be non-empty positive integers")
    total = float(sum(sample_counts))
    weights = [float(v) / total for v in sample_counts]
    if abs(sum(weights) - 1.0) > 1e-7:
        raise AssertionError("aggregation weights do not sum to one")
    return weights


def weighted_average_state_dicts(states: Sequence[TensorMap], weights: Sequence[float]) -> dict[str, torch.Tensor]:
    if not states or len(states) != len(weights):
        raise ValueError("states and weights must be non-empty and have equal length")
    if abs(float(sum(weights)) - 1.0) > 1e-7:
        raise ValueError("weights must sum to one")
    keys = tuple(states[0].keys())
    if any(tuple(state.keys()) != keys for state in states[1:]):
        raise ValueError("all state dictionaries must have identical ordered keys")
    averaged: dict[str, torch.Tensor] = {}
    for key in keys:
        reference = states[0][key]
        accumulator = torch.zeros_like(reference, dtype=torch.float64, device="cpu")
        for state, weight in zip(states, weights):
            accumulator += state[key].detach().to(device="cpu", dtype=torch.float64) * float(weight)
        if reference.dtype.is_floating_point:
            averaged[key] = accumulator.to(dtype=reference.dtype)
        else:
            averaged[key] = accumulator.round().to(dtype=reference.dtype)
    return averaged


def trainable_reference(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}


def fedprox_penalty(model: nn.Module, reference: TensorMap) -> torch.Tensor:
    terms = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if name not in reference:
                raise KeyError(f"missing reference parameter: {name}")
            terms.append((parameter - reference[name].to(parameter.device)).pow(2).sum())
    if not terms:
        return torch.zeros((), dtype=torch.float32)
    return torch.stack(terms).sum()


def zero_control(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: torch.zeros_like(parameter.detach(), device="cpu")
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def scaffold_correct_gradients(
    model: nn.Module,
    server_control: TensorMap,
    client_control: TensorMap,
) -> None:
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad or parameter.grad is None:
                continue
            parameter.grad.add_(
                server_control[name].to(parameter.device) - client_control[name].to(parameter.device)
            )


def scaffold_client_control_update(
    global_parameters: TensorMap,
    local_model: nn.Module,
    server_control: TensorMap,
    client_control: TensorMap,
    *,
    local_steps: int,
    learning_rate: float,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    if local_steps <= 0 or learning_rate <= 0:
        raise ValueError("local_steps and learning_rate must be positive")
    new_control: dict[str, torch.Tensor] = {}
    delta_control: dict[str, torch.Tensor] = {}
    local_parameters = dict(local_model.named_parameters())
    scale = 1.0 / (local_steps * learning_rate)
    for name, old_client in client_control.items():
        global_value = global_parameters[name].detach().cpu()
        local_value = local_parameters[name].detach().cpu()
        updated = old_client - server_control[name] + scale * (global_value - local_value)
        new_control[name] = updated
        delta_control[name] = updated - old_client
    return new_control, delta_control


def scaffold_server_control_update(
    server_control: TensorMap,
    client_deltas: Sequence[TensorMap],
    weights: Sequence[float],
    *,
    participation_fraction: float,
) -> dict[str, torch.Tensor]:
    if not 0.0 < participation_fraction <= 1.0:
        raise ValueError("participation_fraction must be in (0, 1]")
    average_delta = weighted_average_state_dicts(client_deltas, weights)
    return {
        name: server_control[name] + participation_fraction * average_delta[name]
        for name in server_control
    }

