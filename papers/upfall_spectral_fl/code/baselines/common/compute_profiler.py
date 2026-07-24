"""每轮 wall-clock 计时。"""
from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator


class ComputeProfiler:
    def __init__(self) -> None:
        self.selection_time = 0.0
        self.train_time = 0.0
        self.aggregation_time = 0.0

    def reset(self) -> None:
        self.selection_time = 0.0
        self.train_time = 0.0
        self.aggregation_time = 0.0

    @contextmanager
    def section(self, name: str) -> Generator[None, None, None]:
        t0 = time.perf_counter()
        yield
        elapsed = time.perf_counter() - t0
        if name == "selection":
            self.selection_time += elapsed
        elif name == "train":
            self.train_time += elapsed
        elif name == "aggregation":
            self.aggregation_time += elapsed

    def as_dict(self) -> dict[str, float]:
        return {
            "selection_time_sec": self.selection_time,
            "train_time_sec": self.train_time,
            "aggregation_time_sec": self.aggregation_time,
        }
