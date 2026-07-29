"""Deterministic, evaluation-only corruption operators."""
from __future__ import annotations

import math
import random

import torch


def deterministic_missing_mask(n: int, rate: float, seed: int) -> torch.Tensor:
    if n < 0 or not 0.0 <= rate <= 1.0:
        raise ValueError("n must be non-negative and rate must be in [0, 1]")
    count = int(round(n * rate))
    indices = list(range(n))
    random.Random(seed).shuffle(indices)
    mask = torch.zeros(n, dtype=torch.bool)
    if count:
        mask[indices[:count]] = True
    return mask


def zero_missing_samples(x: torch.Tensor, missing_mask: torch.Tensor) -> torch.Tensor:
    if x.shape[0] != len(missing_mask):
        raise ValueError("mask length must match batch size")
    out = x.clone()
    out[missing_mask.to(device=x.device)] = 0
    return out


def add_awgn_at_snr(x: torch.Tensor, snr_db: float, seed: int) -> torch.Tensor:
    """Add per-sample AWGN at the requested RMS signal-to-noise ratio."""
    if not math.isfinite(float(snr_db)):
        return x.clone()
    work = x.float()
    reduce_dims = tuple(range(1, work.ndim))
    signal_rms = work.pow(2).mean(dim=reduce_dims, keepdim=True).sqrt()
    noise_rms = signal_rms / (10.0 ** (float(snr_db) / 20.0))
    generator = torch.Generator(device=work.device)
    generator.manual_seed(int(seed))
    noise = torch.randn(work.shape, generator=generator, device=work.device, dtype=work.dtype)
    raw_rms = noise.pow(2).mean(dim=reduce_dims, keepdim=True).sqrt().clamp(min=1e-12)
    noise = noise * (noise_rms / raw_rms)
    return (work + noise).to(dtype=x.dtype)


def shift_sequence(x: torch.Tensor, offset: int, time_dim: int = 1) -> torch.Tensor:
    """Zero-padded temporal shift; positive offset means delayed observations."""
    if time_dim < 0:
        time_dim += x.ndim
    if not 0 <= time_dim < x.ndim:
        raise ValueError("invalid time_dim")
    steps = x.shape[time_dim]
    if abs(offset) >= steps:
        return torch.zeros_like(x)
    if offset == 0:
        return x.clone()
    out = torch.zeros_like(x)
    source = [slice(None)] * x.ndim
    target = [slice(None)] * x.ndim
    if offset > 0:
        source[time_dim] = slice(0, steps - offset)
        target[time_dim] = slice(offset, steps)
    else:
        advance = -offset
        source[time_dim] = slice(advance, steps)
        target[time_dim] = slice(0, steps - advance)
    out[tuple(target)] = x[tuple(source)]
    return out

