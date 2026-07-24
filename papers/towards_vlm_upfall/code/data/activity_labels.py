"""UP-Fall 11 类活动标签（对照 Sensors 2019 / HAR-UP 官方 schema）。"""
from __future__ import annotations

# prompt 展示用英文描述
ACTIVITY_ID_TO_NAME: dict[int, str] = {
    1: "Falling forward using hands",
    2: "Falling forward using knees",
    3: "Falling backwards",
    4: "Falling sideways",
    5: "Falling sitting in empty chair",
    6: "Walking",
    7: "Standing",
    8: "Sitting",
    9: "Picking up an object",
    10: "Jumping",
    11: "Lying down",
}

# parser 只认 canonical token
ACTIVITY_ID_TO_CANONICAL: dict[int, str] = {i: f"activity_{i}" for i in range(1, 12)}

CANONICAL_TO_ACTIVITY_ID: dict[str, int] = {v: k for k, v in ACTIVITY_ID_TO_CANONICAL.items()}

NUM_ACTIVITIES = 11

FALL_ACTIVITY_IDS = frozenset(range(1, 6))
ADL_ACTIVITY_IDS = frozenset(range(6, 12))


def activity_name(activity_id: int) -> str:
    if activity_id not in ACTIVITY_ID_TO_NAME:
        raise KeyError(f"未知 activity_id: {activity_id}")
    return ACTIVITY_ID_TO_NAME[activity_id]


def is_fall_activity(activity_id: int) -> bool:
    return activity_id in FALL_ACTIVITY_IDS
