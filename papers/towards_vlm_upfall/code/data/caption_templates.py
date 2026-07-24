"""template_v1：基于 activity 标签的低成本训练文本（非 Gemini fine-grained）。"""
from __future__ import annotations

from data.activity_labels import activity_name, is_fall_activity


def structured_caption_template(activity_id: int) -> dict:
    name = activity_name(activity_id)
    fall = is_fall_activity(activity_id)
    return {
        "scene": "Indoor laboratory setting with stable frontal camera view.",
        "subject": "Young adult subject performing a scripted activity.",
        "body": f"The subject performs: {name}.",
        "interaction": "Interaction with floor or furniture may occur during the action.",
        "event": name,
        "activity_id": activity_id,
        "is_fall": fall,
    }


def caption_text_from_structured(struct: dict) -> str:
    return (
        f"Scene: {struct['scene']} "
        f"Subject: {struct['subject']} "
        f"Body: {struct['body']} "
        f"Interaction: {struct['interaction']} "
        f"Event: {struct['event']}"
    )


def binary_answer_text(activity_id: int) -> str:
    return "fall" if is_fall_activity(activity_id) else "non-fall"


def multiclass_answer_text(activity_id: int) -> str:
    return f"activity_{activity_id}"
