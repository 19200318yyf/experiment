#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
from pathlib import Path


def line_hits(text: str, pattern: str) -> list[tuple[int, str]]:
    regex = re.compile(pattern)
    return [
        (index, line.strip())
        for index, line in enumerate(text.splitlines(), start=1)
        if not line.lstrip().startswith("%") and regex.search(line)
    ]


def render_hits(title: str, hits: list[tuple[int, str]], limit: int | None = None) -> list[str]:
    shown = hits if limit is None else hits[:limit]
    output = [f"## {title}", "", f"共 {len(hits)} 处。", ""]
    output.extend(f"- 第 {line_number} 行：`{line}`" for line_number, line in shown)
    if limit is not None and len(hits) > limit:
        output.append(f"- 其余 {len(hits) - limit} 处未展开。")
    output.append("")
    return output


def extract_bib_keys(text: str) -> list[str]:
    return re.findall(r"(?im)^@[A-Za-z]+\s*\{\s*([^,\s]+)\s*,", text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, default=Path(__file__).resolve().parents[5] / "1.tex")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "THESIS_STATIC_AUDIT.md")
    args = parser.parse_args()
    text = args.tex.read_text(encoding="utf-8")
    active_text = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("%")
    )

    citations = set()
    for match in re.finditer(r"\\cite\w*\{([^}]+)\}", active_text):
        citations.update(key.strip() for key in match.group(1).split(",") if key.strip())
    bibliography = re.findall(r"\\bibliography\{([^}]+)\}", active_text)
    missing_bibliographies = []
    bibliography_paths = []
    for declaration in bibliography:
        for name in declaration.split(","):
            candidate = args.tex.parent / f"{name.strip()}.bib"
            if not candidate.exists():
                missing_bibliographies.append(candidate)
            else:
                bibliography_paths.append(candidate)

    bib_keys = []
    for path in bibliography_paths:
        bib_keys.extend(extract_bib_keys(path.read_text(encoding="utf-8")))
    duplicate_keys = sorted({key for key in bib_keys if bib_keys.count(key) > 1})
    missing_citations = sorted(citations - set(bib_keys))

    recent_keys = sorted(key for key in citations if re.search(r"20(25|26)", key))
    lines = [
        "# 论文静态一致性审计",
        "",
        f"源文件：`{args.tex}`",
        "",
        f"引用键总数：{len(citations)}；键名中明确包含 2025/2026 的条目：{len(recent_keys)}。",
        "",
        "## BibTeX 状态",
        "",
    ]
    if missing_bibliographies:
        lines.extend(f"- 缺失：`{path}`" for path in missing_bibliographies)
    else:
        lines.extend(
            [
                "- 所有 `\\bibliography{}` 声明均能找到对应文件。",
                f"- BibTeX 条目 {len(bib_keys)} 个，唯一键 {len(set(bib_keys))} 个。",
                f"- 重复键 {len(duplicate_keys)} 个；正文缺失引用键 {len(missing_citations)} 个。",
            ]
        )
        lines.extend(f"- 重复键：`{key}`" for key in duplicate_keys)
        lines.extend(f"- 缺失引用键：`{key}`" for key in missing_citations)
        verification = Path(__file__).resolve().parents[1] / "REFERENCE_VERIFICATION_2025_2026.md"
        if verification.exists():
            lines.append("- 2025--2026 年条目的正式出版信息核对见 `REFERENCE_VERIFICATION_2025_2026.md`。")
    lines.extend(["", "## 2025--2026 引用键", ""])
    lines.extend(f"- `{key}`" for key in recent_keys)
    lines.append("")
    lines.extend(render_hits("章节/小节小结", line_hits(text, r"\\(sub)*section\{(本章|本节)小结\}")))
    lines.extend(render_hits("学位论文式过渡", line_hits(text, r"本章主要|下一章|后续实验将|自然过渡"), limit=50))
    lines.extend(render_hits("内部实验编号", line_hits(text, r"\bA[0-9][A-Z]{0,5}\b"), limit=80))
    lines.extend(render_hits("匿名活动标签", line_hits(text, r"Act\s*\d+|跌倒[1-5]|日常[1-6]"), limit=50))
    lines.extend(render_hits("待统一算法符号", line_hits(text, r"\\Delta_[iv]|Q_\{cv\}|\\operatorname\{Concat\}"), limit=50))
    args.output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
