"""Shared protocol helpers for external-method runners."""
from __future__ import annotations

import math
import re


def sample_trial(sample: dict) -> int:
    if sample.get("trial") is not None:
        return int(sample["trial"])
    event_id = str(sample.get("event_id", ""))
    match = re.search(r"_T(\d+)$", event_id)
    if match is None:
        raise ValueError(f"cannot parse trial from event_id={event_id!r}")
    return int(match.group(1))


def split_inner_val(train_samples: list[dict], trial: int) -> tuple[list[dict], list[dict]]:
    selected = [sample for sample in train_samples if sample_trial(sample) == trial]
    remaining = [sample for sample in train_samples if sample_trial(sample) != trial]
    if not selected or not remaining:
        raise ValueError(
            f"inner_val_trial={trial} split is empty: train={len(remaining)} val={len(selected)}"
        )
    return remaining, selected


def cosine_learning_rate(
    base: float,
    round_index: int,
    rounds: int,
    warmup_rounds: int = 5,
    min_learning_rate: float = 1e-5,
) -> float:
    step = round_index + 1
    warmup = max(int(warmup_rounds), 0)
    if warmup and step <= warmup:
        return base * step / warmup
    progress = (step - warmup) / max(rounds - warmup, 1)
    progress = min(max(progress, 0.0), 1.0)
    return min_learning_rate + 0.5 * (base - min_learning_rate) * (1.0 + math.cos(math.pi * progress))
