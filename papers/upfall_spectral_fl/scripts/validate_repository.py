"""Run repository checks that do not require generated datasets or checkpoints."""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKSPACE.parents[1]


def check_python_syntax() -> None:
    failures: list[str] = []
    for path in sorted(WORKSPACE.rglob("*.py")):
        if any(part in {"runs", "generated", "__pycache__"} for part in path.parts):
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeError) as exc:
            failures.append(f"{path.relative_to(REPO_ROOT)}: {exc}")
    if failures:
        raise RuntimeError("Python syntax check failed:\n" + "\n".join(failures))


def run_script(relative_path: str, *args: str) -> None:
    command = [sys.executable, "-B", str(WORKSPACE / relative_path), *args]
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def main() -> None:
    check_python_syntax()
    run_script("code/tools/test_fusion_fair_init.py")
    run_script("code/tools/test_protocol_integrity.py")
    run_script("code/tools/test_label_schema_v2.py")
    run_script("code/tools/test_aggregation.py")
    run_script("code/tools/verify_protocol.py", "--manifest-only")
    print("repository validation passed")


if __name__ == "__main__":
    main()
