"""生成 UPFall SFT JSONL（仅 train split）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from data.caption_templates import (
    binary_answer_text,
    caption_text_from_structured,
    multiclass_answer_text,
    structured_caption_template,
)
from data.gemini_captions import load_gemini_caption_rows
from data.sft_naming import ASSISTANT_MODES, CAPTION_SOURCES, sft_jsonl_filename
from data.upfall_video_dataset import build_samples, load_manifest_rows
from paths import CAPTION_DIR, GEMINI_CAPTION_V1, SFT_DIR
from vlm.prompts import binary_prompt, multiclass_prompt


def build_caption_rows(caption_source: str = "template_v1") -> list[dict]:
    train_rows = load_manifest_rows(split="train")
    if caption_source == "gemini_v1":
        gemini_by_event = {r["event_id"]: r for r in load_gemini_caption_rows()}
        out = []
        fallback = []
        for row in train_rows:
            eid = row["event_id"]
            aid = int(row["activity"])
            if eid in gemini_by_event:
                out.append(gemini_by_event[eid])
            else:
                fallback.append(eid)
                struct = structured_caption_template(aid)
                out.append(
                    {
                        "event_id": eid,
                        "activity": aid,
                        "caption_source": "template_v1_fallback",
                        "structured": struct,
                        "caption_text": caption_text_from_structured(struct),
                    }
                )
        if fallback:
            print(
                f"[警告] gemini_v1 缺少 {len(fallback)} 条，已用 template_v1 回退: "
                f"{fallback[:3]}{'...' if len(fallback) > 3 else ''}"
            )
        return out

    out = []
    for row in train_rows:
        aid = int(row["activity"])
        if caption_source == "template_v1":
            struct = structured_caption_template(aid)
        else:
            raise ValueError(f"未实现 caption_source: {caption_source}")
        out.append(
            {
                "event_id": row["event_id"],
                "activity": aid,
                "caption_source": caption_source,
                "structured": struct,
                "caption_text": caption_text_from_structured(struct),
            }
        )
    return out


def _thinking_text(cap: dict, caption_source: str) -> str:
    if cap.get("caption_source") in ("gemini_v1",) or caption_source == "gemini_v1":
        if cap.get("caption_source") == "template_v1_fallback":
            struct = cap["structured"]
            return (
                f"Scene: {struct['scene']} Body: {struct['body']} Event: {struct['event']}"
            )
        struct = cap.get("structured") or {}
        return cap.get("caption_text") or struct.get("general_caption") or ""
    struct = cap["structured"]
    return (
        f"Scene: {struct['scene']} Body: {struct['body']} Event: {struct['event']}"
    )


def _assistant_binary(
    activity_id: int,
    cap: dict,
    caption_source: str,
    assistant_mode: str,
) -> str:
    ans = binary_answer_text(activity_id)
    if assistant_mode == "answer_only":
        return f"<answer>{ans}</answer>"
    thinking = _thinking_text(cap, caption_source)
    return f"<thinking>{thinking}</thinking>\n<answer>{ans}</answer>"


def _assistant_multiclass(
    activity_id: int,
    cap: dict,
    caption_source: str,
    assistant_mode: str,
) -> str:
    ans = multiclass_answer_text(activity_id)
    if assistant_mode == "answer_only":
        return f"<answer>{ans}</answer>"
    thinking = _thinking_text(cap, caption_source)
    return f"<thinking>{thinking}</thinking>\n<answer>{ans}</answer>"


def build_sft_jsonl(
    task: str,
    caption_source: str = "template_v1",
    assistant_mode: str = "template_thinking",
) -> Path:
    if assistant_mode not in ASSISTANT_MODES:
        raise ValueError(f"未知 assistant_mode: {assistant_mode}")
    if caption_source not in CAPTION_SOURCES:
        raise ValueError(f"未知 caption_source: {caption_source}")

    CAPTION_DIR.mkdir(parents=True, exist_ok=True)
    SFT_DIR.mkdir(parents=True, exist_ok=True)
    captions = build_caption_rows(caption_source)

    if caption_source == "gemini_v1":
        cap_path = CAPTION_DIR / "upfall_structured_train_gemini_v1.jsonl"
        if not cap_path.exists() and GEMINI_CAPTION_V1.is_file():
            cap_path.write_text(GEMINI_CAPTION_V1.read_text(encoding="utf-8"), encoding="utf-8")
    else:
        cap_path = CAPTION_DIR / f"upfall_structured_train_{caption_source}.jsonl"
        with open(cap_path, "w", encoding="utf-8") as f:
            for row in captions:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    user_prompt = binary_prompt() if task == "binary" else multiclass_prompt()
    sft_path = SFT_DIR / sft_jsonl_filename(task, caption_source, assistant_mode)
    cap_by_event = {r["event_id"]: r for r in captions}
    train_samples = build_samples(split="train", task=task)
    with open(sft_path, "w", encoding="utf-8") as f:
        for sample in train_samples:
            cap = cap_by_event[sample["event_id"]]
            aid = int(sample["activity"])
            if task == "binary":
                assistant = _assistant_binary(aid, cap, caption_source, assistant_mode)
            else:
                assistant = _assistant_multiclass(aid, cap, caption_source, assistant_mode)
            record = {
                "event_id": sample["event_id"],
                "task": task,
                "caption_source": caption_source,
                "assistant_mode": assistant_mode,
                "user_prompt": user_prompt,
                "assistant": assistant,
                "label": sample["label"],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return sft_path


def main():
    parser = argparse.ArgumentParser(description="生成 UPFall SFT 训练 JSONL")
    parser.add_argument("--task", choices=["binary", "multiclass", "both"], default="both")
    parser.add_argument("--caption-source", choices=list(CAPTION_SOURCES), default="template_v1")
    parser.add_argument(
        "--assistant-mode",
        choices=list(ASSISTANT_MODES),
        default="template_thinking",
    )
    args = parser.parse_args()
    tasks = ["binary", "multiclass"] if args.task == "both" else [args.task]
    for t in tasks:
        path = build_sft_jsonl(
            t,
            caption_source=args.caption_source,
            assistant_mode=args.assistant_mode,
        )
        print(f"已写入: {path}")


if __name__ == "__main__":
    main()
