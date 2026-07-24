"""联邦通信量追踪：按实际传输张量计字节。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def tensor_bytes(state_dict: dict[str, torch.Tensor]) -> int:
    total = 0
    for t in state_dict.values():
        if isinstance(t, torch.Tensor):
            total += t.numel() * t.element_size()
    return total


class CommTracker:
    """记录每轮 upload/download 与实际参与客户端。"""

    def __init__(self) -> None:
        self.rounds: list[dict[str, Any]] = []
        self._current: dict[str, Any] | None = None

    def start_round(self, round_idx: int) -> None:
        self._current = {
            "round": round_idx,
            "selected_clients": [],
            "download_bytes": 0,
            "upload_bytes": 0,
            "total_bytes": 0,
            "client_modalities": {},
            "selection_time_sec": 0.0,
            "train_time_sec": 0.0,
            "aggregation_time_sec": 0.0,
        }

    def set_selected_clients(self, client_ids: list[int]) -> None:
        if self._current is not None:
            self._current["selected_clients"] = list(client_ids)

    def set_client_modalities(self, mapping: dict[int | str, list[str]]) -> None:
        if self._current is not None:
            self._current["client_modalities"] = {str(k): v for k, v in mapping.items()}

    def add_download(self, state_dict: dict[str, torch.Tensor], multiplier: int = 1) -> int:
        nbytes = tensor_bytes(state_dict) * multiplier
        if self._current is not None:
            self._current["download_bytes"] += nbytes
        return nbytes

    def add_upload(self, state_dict: dict[str, torch.Tensor]) -> int:
        nbytes = tensor_bytes(state_dict)
        if self._current is not None:
            self._current["upload_bytes"] += nbytes
        return nbytes

    def set_times(
        self,
        selection: float = 0.0,
        train: float = 0.0,
        aggregation: float = 0.0,
    ) -> None:
        if self._current is not None:
            self._current["selection_time_sec"] = selection
            self._current["train_time_sec"] = train
            self._current["aggregation_time_sec"] = aggregation

    def end_round(self) -> dict[str, Any]:
        if self._current is None:
            return {}
        self._current["total_bytes"] = (
            self._current["download_bytes"] + self._current["upload_bytes"]
        )
        rec = dict(self._current)
        self.rounds.append(rec)
        self._current = None
        return rec

    @property
    def cumulative_bytes(self) -> int:
        return sum(r["total_bytes"] for r in self.rounds)

    def summary(self) -> dict[str, Any]:
        return {
            "cumulative_upload_bytes": sum(r["upload_bytes"] for r in self.rounds),
            "cumulative_download_bytes": sum(r["download_bytes"] for r in self.rounds),
            "cumulative_total_bytes": self.cumulative_bytes,
            "num_rounds": len(self.rounds),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"rounds": self.rounds, "summary": self.summary()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    def save_jsonl(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for rec in self.rounds:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
