"""Canonical UP-Fall 11-class names used by analysis and paper figures."""
from __future__ import annotations

ACTIVITY_NAMES_ZH = (
    "向前跌倒（手撑）",
    "向前跌倒（膝着地）",
    "向后跌倒",
    "侧向跌倒",
    "坐姿跌落（空椅）",
    "行走",
    "站立",
    "坐下",
    "捡拾物品",
    "跳跃",
    "躺卧",
)

ACTIVITY_NAMES_EN = (
    "Falling forward using hands",
    "Falling forward using knees",
    "Falling backwards",
    "Falling sideways",
    "Falling sitting in empty chair",
    "Walking",
    "Standing",
    "Sitting",
    "Picking up an object",
    "Jumping",
    "Lying down",
)

if len(ACTIVITY_NAMES_ZH) != 11 or len(ACTIVITY_NAMES_EN) != 11:
    raise RuntimeError("UP-Fall activity label count must be 11")
