"""加载 Gemini 结构化 caption（train only）。"""
from __future__ import annotations

import json
from pathlib import Path

try:
    from paths import CAPTION_DIR, GEMINI_CAPTION_V1
except ImportError:
    _root = Path(__file__).resolve().parents[2]
    CAPTION_DIR = _root / "data" / "captions"
    GEMINI_CAPTION_V1 = _root / "upfall_structured_train_gemini_v1.jsonl"


def resolve_gemini_caption_path() -> Path:
    if GEMINI_CAPTION_V1.is_file():
        return GEMINI_CAPTION_V1
    alt = CAPTION_DIR / "upfall_structured_train_gemini_v1.jsonl"
    if alt.is_file():
        return alt
    raise FileNotFoundError(
        "未找到 upfall_structured_train_gemini_v1.jsonl，请放在工作区根目录或 data/captions/"
    )


def load_gemini_caption_rows(require_parse_ok: bool = True) -> list[dict]:
    path = resolve_gemini_caption_path()
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if require_parse_ok and not row.get("parse_ok", True):
                continue
            rows.append(row)
    return rows


def gemini_caption_by_event(require_parse_ok: bool = True) -> dict[str, dict]:
    return {r["event_id"]: r for r in load_gemini_caption_rows(require_parse_ok=require_parse_ok)}
