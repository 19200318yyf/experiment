"""解析 VLM 输出 <answer> 标签。"""
from __future__ import annotations

import re

from data.activity_labels import CANONICAL_TO_ACTIVITY_ID

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
_ACTIVITY_RE = re.compile(r"activity[_\s-]*(\d+)", re.IGNORECASE)


def extract_answer_text(response: str) -> str | None:
    m = _ANSWER_RE.search(response or "")
    if m:
        return m.group(1).strip().lower()
    # 回退：取末行非空文本
    lines = [ln.strip() for ln in (response or "").splitlines() if ln.strip()]
    return lines[-1].lower() if lines else None


def parse_binary(response: str) -> int | None:
    text = extract_answer_text(response)
    if text is None:
        return None
    if "non-fall" in text or "nonfall" in text or text in {"adl", "normal", "no"}:
        return 0
    if "fall" in text:
        return 1
    return None


def parse_multiclass(response: str) -> int | None:
    text = extract_answer_text(response)
    if text is None:
        return None
    # 优先 canonical activity_N
    m = _ACTIVITY_RE.search(text)
    if m:
        activity_id = int(m.group(1))
        if 1 <= activity_id <= 11:
            return activity_id - 1
    # 直接匹配 canonical token
    token = text.replace(" ", "").replace("-", "_")
    if token in CANONICAL_TO_ACTIVITY_ID:
        return CANONICAL_TO_ACTIVITY_ID[token] - 1
    return None


def parse_response(response: str, task: str) -> int | None:
    if task == "binary":
        return parse_binary(response)
    if task == "multiclass":
        return parse_multiclass(response)
    raise ValueError(f"未知 task: {task}")
