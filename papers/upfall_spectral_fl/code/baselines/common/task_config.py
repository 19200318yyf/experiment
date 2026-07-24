"""二分类 / 11 类多分类任务配置。"""
from __future__ import annotations

from constants import NUM_CLASSES_BINARY, NUM_CLASSES_MULTICLASS

TASK_BINARY = "binary"
TASK_MULTICLASS = "multiclass"


def label_meta_multiclass() -> dict:
    return {
        "task": TASK_MULTICLASS,
        "label_schema": "activity_11",
        "num_classes": NUM_CLASSES_MULTICLASS,
        "label_key": "multiclass_label",
    }


def label_meta_binary() -> dict:
    return {
        "task": TASK_BINARY,
        "label_schema": "fall_positive_v2",
        "positive_class": "fall",
        "positive_label": 1,
        "num_classes": NUM_CLASSES_BINARY,
        "label_key": "binary_label",
    }


def resolve_task(task: str) -> dict:
    """返回 label_key、num_classes 及 result.json 元数据。"""
    if task == TASK_MULTICLASS:
        meta = label_meta_multiclass()
        return {**meta, "num_classes": NUM_CLASSES_MULTICLASS}
    if task == TASK_BINARY:
        meta = label_meta_binary()
        return {**meta, "num_classes": NUM_CLASSES_BINARY}
    raise ValueError(f"未知 task: {task}，可选 binary / multiclass")


def task_tag(task: str) -> str:
    return TASK_MULTICLASS if task == TASK_MULTICLASS else TASK_BINARY
