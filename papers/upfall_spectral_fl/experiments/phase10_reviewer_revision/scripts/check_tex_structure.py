#!/usr/bin/env python3
"""Data-free structural checks for the thesis TeX source."""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def strip_comment(line: str) -> str:
    for index, char in enumerate(line):
        if char != "%":
            continue
        slashes = 0
        cursor = index - 1
        while cursor >= 0 and line[cursor] == "\\":
            slashes += 1
            cursor -= 1
        if slashes % 2 == 0:
            return line[:index]
    return line


def check_braces(text: str) -> None:
    depth = 0
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = strip_comment(raw)
        for index, char in enumerate(line):
            if char not in "{}":
                continue
            slashes = 0
            cursor = index - 1
            while cursor >= 0 and line[cursor] == "\\":
                slashes += 1
                cursor -= 1
            if slashes % 2:
                continue
            depth += 1 if char == "{" else -1
            if depth < 0:
                raise AssertionError(f"extra closing brace at line {line_number}")
    if depth:
        raise AssertionError(f"unbalanced braces: final depth={depth}")


def check_environments(text: str) -> None:
    stack: list[tuple[str, int]] = []
    pattern = re.compile(r"\\(begin|end)\{([^}]+)\}")
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = strip_comment(raw)
        for action, environment in pattern.findall(line):
            if action == "begin":
                stack.append((environment, line_number))
                continue
            if not stack:
                raise AssertionError(f"unexpected end{{{environment}}} at line {line_number}")
            opened, opened_line = stack.pop()
            if opened != environment:
                raise AssertionError(
                    f"environment mismatch: begin{{{opened}}} at line {opened_line}, "
                    f"end{{{environment}}} at line {line_number}"
                )
    if stack:
        environment, line_number = stack[-1]
        raise AssertionError(f"unclosed begin{{{environment}}} at line {line_number}")


def check_labels(text: str) -> None:
    active = "\n".join(strip_comment(line) for line in text.splitlines())
    labels = re.findall(r"\\label\{([^}]+)\}", active)
    duplicates = sorted(label for label in set(labels) if labels.count(label) > 1)
    if duplicates:
        raise AssertionError(f"duplicate labels: {duplicates}")
    references = set(re.findall(r"\\(?:ref|eqref|autoref)\{([^}]+)\}", active))
    unresolved = sorted(references - set(labels))
    if unresolved:
        raise AssertionError(f"unresolved references: {unresolved}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tex", type=Path, default=Path(__file__).resolve().parents[5] / "1.tex")
    args = parser.parse_args()
    text = args.tex.read_text(encoding="utf-8")
    check_braces(text)
    check_environments(text)
    check_labels(text)
    print(f"TeX structure ok: {args.tex}")


if __name__ == "__main__":
    main()
