#!/usr/bin/env python3
"""Render a Chinese, publication-grade UP-Fall confusion matrix."""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
TOOLS = CODE / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from activity_labels import ACTIVITY_NAMES_ZH


def load_predictions(paths: list[Path]) -> tuple[np.ndarray, np.ndarray]:
    y_true: list[int] = []
    y_pred: list[int] = []
    for path in paths:
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            y_true.append(int(row["true_label"]))
            y_pred.append(int(row["pred_label"]))
    return np.asarray(y_true), np.asarray(y_pred)


def normalized_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    matrix = np.zeros((11, 11), dtype=float)
    for truth, pred in zip(y_true, y_pred):
        matrix[int(truth), int(pred)] += 1
    row_sums = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums != 0) * 100.0


COLOR_STOPS = (
    (0.00, (247, 251, 255)),
    (0.25, (198, 219, 239)),
    (0.50, (107, 174, 214)),
    (0.75, (33, 113, 181)),
    (1.00, (8, 48, 107)),
)


def blue_color(value: float) -> tuple[int, int, int]:
    position = min(max(float(value) / 100.0, 0.0), 1.0)
    for index in range(len(COLOR_STOPS) - 1):
        left_position, left = COLOR_STOPS[index]
        right_position, right = COLOR_STOPS[index + 1]
        if position <= right_position:
            ratio = (position - left_position) / (right_position - left_position)
            return tuple(round(a + ratio * (b - a)) for a, b in zip(left, right))
    return COLOR_STOPS[-1][1]


def font_path() -> Path:
    candidates = (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("no Chinese font found; install Microsoft YaHei, SimHei, Noto CJK, or WenQuanYi")


def _rotated_text(image: Image.Image, position: tuple[int, int], text: str, font: ImageFont.FreeTypeFont) -> None:
    box = font.getbbox(text)
    width = box[2] - box[0] + 30
    height = box[3] - box[1] + 30
    layer = Image.new("RGBA", (width, height), (255, 255, 255, 0))
    ImageDraw.Draw(layer).text((width // 2, height // 2), text, font=font, fill=(23, 36, 59, 255), anchor="mm")
    layer = layer.rotate(38, expand=True, resample=Image.Resampling.BICUBIC)
    image.paste(layer, (position[0] - layer.width // 2, position[1] - layer.height // 2), layer)


def _render_svg(matrix: np.ndarray, output: Path) -> None:
    left, top, cell = 330, 60, 82
    grid = 11 * cell
    width, height = 1400, 1250
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;fill:#17243b}</style>',
    ]
    for row in range(11):
        for column in range(11):
            x = left + column * cell
            y = top + row * cell
            color = "#%02x%02x%02x" % blue_color(matrix[row, column])
            text_color = "white" if matrix[row, column] >= 52.0 else "#17243b"
            elements.append(f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{color}" stroke="white" stroke-width="2"/>')
            elements.append(f'<text x="{x + cell / 2}" y="{y + cell / 2 + 6}" font-size="17" text-anchor="middle" fill="{text_color}" style="fill:{text_color}">{matrix[row, column]:.1f}</text>')
    for index, label in enumerate(ACTIVITY_NAMES_ZH):
        y = top + index * cell + cell / 2 + 6
        x = left + index * cell + cell / 2
        elements.append(f'<text x="{left - 18}" y="{y}" font-size="19" text-anchor="end">{html.escape(label)}</text>')
        elements.append(f'<text x="{x}" y="{top + grid + 32}" font-size="18" text-anchor="end" transform="rotate(-38 {x} {top + grid + 32})">{html.escape(label)}</text>')
    elements.append(f'<text x="{left + grid / 2}" y="{height - 25}" font-size="28" text-anchor="middle">预测类别</text>')
    elements.append(f'<text x="42" y="{top + grid / 2}" font-size="28" text-anchor="middle" transform="rotate(-90 42 {top + grid / 2})">真实类别</text>')
    elements.append('</svg>')
    output.write_text("\n".join(elements) + "\n", encoding="utf-8")


def render(matrix: np.ndarray, output_prefix: Path) -> None:
    if matrix.shape != (11, 11):
        raise ValueError(f"expected an 11x11 matrix, found {matrix.shape}")
    width, height = 5200, 4700
    left, top, cell = 1350, 180, 300
    grid = 11 * cell
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    path = font_path()
    number_font = ImageFont.truetype(str(path), 78)
    label_font = ImageFont.truetype(str(path), 82)
    axis_font = ImageFont.truetype(str(path), 116)
    small_font = ImageFont.truetype(str(path), 62)

    for row in range(11):
        for column in range(11):
            x0 = left + column * cell
            y0 = top + row * cell
            x1, y1 = x0 + cell, y0 + cell
            value = float(matrix[row, column])
            draw.rectangle((x0, y0, x1, y1), fill=blue_color(value), outline="white", width=7)
            text_color = "white" if value >= 52.0 else "#17243b"
            draw.text(((x0 + x1) // 2, (y0 + y1) // 2), f"{value:.1f}", font=number_font, fill=text_color, anchor="mm")

    for index, label in enumerate(ACTIVITY_NAMES_ZH):
        center = top + index * cell + cell // 2
        draw.text((left - 45, center), label, font=label_font, fill="#17243b", anchor="rm")
        x_center = left + index * cell + cell // 2
        _rotated_text(image, (x_center - 35, top + grid + 300), label, label_font)

    draw.text((left + grid // 2, height - 130), "预测类别", font=axis_font, fill="#17243b", anchor="mm")
    vertical_layer = Image.new("RGBA", (400, 1300), (255, 255, 255, 0))
    ImageDraw.Draw(vertical_layer).text((200, 650), "真实类别", font=axis_font, fill="#17243b", anchor="mm")
    vertical_layer = vertical_layer.rotate(90, expand=True)
    image.paste(vertical_layer, (45, top + grid // 2 - vertical_layer.height // 2), vertical_layer)

    bar_x0, bar_x1 = left + grid + 180, left + grid + 300
    for y in range(top, top + grid):
        value = 100.0 * (top + grid - y) / grid
        draw.line((bar_x0, y, bar_x1, y), fill=blue_color(value), width=2)
    draw.rectangle((bar_x0, top, bar_x1, top + grid), outline="#9aa8b8", width=3)
    for value in (0, 20, 40, 60, 80, 100):
        y = round(top + grid - grid * value / 100.0)
        draw.line((bar_x1, y, bar_x1 + 25, y), fill="#17243b", width=3)
        draw.text((bar_x1 + 42, y), str(value), font=small_font, fill="#17243b", anchor="lm")
    draw.text(((bar_x0 + bar_x1) // 2, top - 75), "比例（%）", font=small_font, fill="#17243b", anchor="mm")

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_prefix.with_suffix(".png"), dpi=(600, 600), optimize=True)
    image.save(output_prefix.with_suffix(".pdf"), "PDF", resolution=600.0)
    _render_svg(matrix, output_prefix.with_suffix(".svg"))
    output_prefix.with_suffix(".json").write_text(
        json.dumps({"labels": list(ACTIVITY_NAMES_ZH), "row_normalized_percent": matrix.tolist()}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    y_true, y_pred = load_predictions(args.predictions)
    if len(y_true) == 0:
        raise ValueError("no predictions found")
    render(normalized_confusion(y_true, y_pred), args.output_prefix)


if __name__ == "__main__":
    main()
