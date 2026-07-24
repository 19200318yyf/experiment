"""VLM 输入帧均匀采样（与 MiniCPM 策略一致）。"""
from __future__ import annotations

from PIL import Image


def default_input_frames(method: str) -> int:
    if "minicpm" in method:
        return 8
    return 1


def sample_vlm_frames(frames: list[Image.Image], input_frames: int) -> list[Image.Image]:
    if not frames:
        return frames
    if input_frames <= 1:
        return [frames[len(frames) // 2]]
    n = min(input_frames, len(frames))
    if n >= len(frames):
        return list(frames)
    step = max(1, len(frames) // n)
    return frames[::step][:n]
