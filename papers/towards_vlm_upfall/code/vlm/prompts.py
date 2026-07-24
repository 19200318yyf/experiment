"""Towards 实验 prompt 模板。"""
from __future__ import annotations

from data.activity_labels import ACTIVITY_ID_TO_CANONICAL, ACTIVITY_ID_TO_NAME


def binary_prompt() -> str:
    return (
        "Is this video a fall?\n"
        "Answer only inside <answer>fall</answer> or <answer>non-fall</answer>."
    )


def multiclass_prompt() -> str:
    lines = [
        "Classify the video into one of the following UPFall activities:",
    ]
    for aid in sorted(ACTIVITY_ID_TO_NAME):
        canon = ACTIVITY_ID_TO_CANONICAL[aid]
        name = ACTIVITY_ID_TO_NAME[aid]
        lines.append(f"{canon}: {name}")
    lines.append("Answer only inside <answer>activity_N</answer>.")
    return "\n".join(lines)


def prompt_for_task(task: str) -> str:
    if task == "binary":
        return binary_prompt()
    if task == "multiclass":
        return multiclass_prompt()
    raise ValueError(f"未知 task: {task}")
