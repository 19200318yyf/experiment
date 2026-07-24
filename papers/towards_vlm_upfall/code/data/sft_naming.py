"""SFT JSONL / checkpoint 命名。"""
from __future__ import annotations

ASSISTANT_MODES = ("template_thinking", "answer_only")
CAPTION_SOURCES = ("template_v1", "gemini_v1")


def caption_source_suffix(caption_source: str) -> str:
    if caption_source in ("template_v1", "", None):
        return ""
    return f"_{caption_source}"


def sft_jsonl_filename(task: str, caption_source: str, assistant_mode: str = "template_thinking") -> str:
    if assistant_mode == "template_thinking":
        return f"{task}_train_{caption_source}.jsonl"
    return f"{task}_train_{caption_source}_{assistant_mode}.jsonl"


def assistant_mode_suffix(assistant_mode: str) -> str:
    if assistant_mode == "template_thinking":
        return ""
    return f"_{assistant_mode}"


def class_weight_suffix(class_weight: str | None) -> str:
    if not class_weight:
        return ""
    return f"_cw{class_weight}"
