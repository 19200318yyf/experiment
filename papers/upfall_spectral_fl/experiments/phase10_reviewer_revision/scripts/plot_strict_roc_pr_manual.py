"""Generate strict held-out ROC/PR curves without relying on matplotlib."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


HERE = Path(__file__).resolve()
PHASE = HERE.parents[1]
DATA = PHASE / "generated_adam_aligned" / "supplemental" / "strict_robustness" / "binary"
OUT = HERE.parents[5] / "figures"
OUT.mkdir(parents=True, exist_ok=True)

FONT_REGULAR = "MicrosoftYaHei"
FONT_BOLD = "MicrosoftYaHeiBold"
pdfmetrics.registerFont(TTFont(FONT_REGULAR, r"C:\Windows\Fonts\msyh.ttc"))
pdfmetrics.registerFont(TTFont(FONT_BOLD, r"C:\Windows\Fonts\msyhbd.ttc"))

truth: list[int] = []
score: list[float] = []
for path in sorted(DATA.glob("fold_*/seed_*/clean_predictions.json")):
    for row in json.loads(path.read_text(encoding="utf-8")):
        truth.append(int(row["true_label"]))
        score.append(float(row["probabilities"][1]))

y = np.asarray(truth, dtype=int)
p = np.asarray(score, dtype=float)
order = np.argsort(-p, kind="stable")
y_sorted = y[order]
p_sorted = p[order]
tp = np.cumsum(y_sorted == 1)
fp = np.cumsum(y_sorted == 0)
positives = max(int((y == 1).sum()), 1)
negatives = max(int((y == 0).sum()), 1)
roc_x = np.r_[0.0, fp / negatives, 1.0]
roc_y = np.r_[0.0, tp / positives, 1.0]
precision = tp / np.maximum(tp + fp, 1)
recall = tp / positives
pr_x = np.r_[0.0, recall, 1.0]
pr_y = np.r_[1.0, precision, positives / len(y)]
roc_auc = float(np.trapezoid(roc_y, roc_x))
pr_order = np.argsort(pr_x)
auprc = float(np.trapezoid(pr_y[pr_order], pr_x[pr_order]))

W, H = 1800, 760
margin_left, margin_bottom = 130, 125
gap, panel_w, panel_h = 120, 700, 500
canvas_w, canvas_h = margin_left + panel_w * 2 + gap + 100, H


def sx(value: float, left: float) -> float:
    return left + value * panel_w


def sy(value: float) -> float:
    return margin_bottom + value * panel_h


def draw_panel(c: canvas.Canvas, left: float, title: str, xlabel: str, ylabel: str, x: np.ndarray, yy: np.ndarray, color: tuple[float, float, float], auc_name: str, auc_value: float, diagonal: bool = False) -> None:
    c.setStrokeColorRGB(0.15, 0.15, 0.15)
    c.setLineWidth(2)
    c.line(left, margin_bottom, left + panel_w, margin_bottom)
    c.line(left, margin_bottom, left, margin_bottom + panel_h)
    c.setFont("Helvetica", 18)
    for tick in np.linspace(0, 1, 6):
        x_pos, y_pos = sx(float(tick), left), sy(float(tick))
        c.setStrokeColorRGB(0.86, 0.86, 0.86)
        c.setLineWidth(1)
        c.line(x_pos, margin_bottom, x_pos, margin_bottom + panel_h)
        c.line(left, y_pos, left + panel_w, y_pos)
        c.setFillColorRGB(0.18, 0.18, 0.18)
        c.drawCentredString(x_pos, margin_bottom - 28, f"{tick:.1f}")
        c.drawRightString(left - 14, y_pos - 5, f"{tick:.1f}")
    if diagonal:
        c.setStrokeColorRGB(0.55, 0.55, 0.55)
        c.setDash(6, 5)
        c.line(left, margin_bottom, left + panel_w, margin_bottom + panel_h)
        c.setDash()
    c.setStrokeColorRGB(*color)
    c.setLineWidth(4)
    path = c.beginPath()
    path.moveTo(sx(float(x[0]), left), sy(float(yy[0])))
    for x_value, y_value in zip(x[1:], yy[1:]):
        path.lineTo(sx(float(x_value), left), sy(float(y_value)))
    c.drawPath(path)
    c.setFillColorRGB(*color)
    c.setFont("Helvetica-Bold", 20)
    c.drawString(left + 22, margin_bottom + panel_h - 42, f"{auc_name} = {auc_value:.3f}")
    c.setFillColorRGB(0.08, 0.08, 0.08)
    c.setFont(FONT_BOLD, 22)
    c.drawCentredString(left + panel_w / 2, margin_bottom + panel_h + 34, title)
    c.setFont(FONT_REGULAR, 18)
    c.drawCentredString(left + panel_w / 2, 50, xlabel)
    c.saveState()
    c.translate(left - 70, margin_bottom + panel_h / 2)
    c.rotate(90)
    c.drawCentredString(0, 0, ylabel)
    c.restoreState()


pdf_path = OUT / "strict_heldout_roc_pr_cn.pdf"
c = canvas.Canvas(str(pdf_path), pagesize=(canvas_w, canvas_h))
c.setTitle("严格未见受试者跌倒检测的 ROC 与精确率—召回率曲线")
draw_panel(
    c,
    100,
    "(a) ROC 曲线",
    "假阳性率",
    "跌倒召回率",
    roc_x,
    roc_y,
    (0.13, 0.40, 0.67),
    "AUROC",
    roc_auc,
    diagonal=True,
)
draw_panel(
    c,
    100 + panel_w + gap,
    "(b) 精确率—召回率曲线",
    "召回率",
    "精确率",
    pr_x,
    pr_y,
    (0.75, 0.25, 0.18),
    "AUPRC",
    auprc,
)
c.save()

print(f"n={len(y)} AUROC={roc_auc:.6f} AUPRC={auprc:.6f}")
