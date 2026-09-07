"""Load preserved CPython 3.13 bytecode into the caller's globals."""
from __future__ import annotations

import marshal
from pathlib import Path

BACKUP = Path(__file__).resolve().parents[1] / "_bytecode_backup"


def exec_pyc(source_path: str | Path, globals_dict: dict) -> None:
    source = Path(source_path).resolve()
    pyc = BACKUP / f"{source.stem}.cpython-313.pyc"
    if not pyc.exists():
        pyc = source.parent / "__pycache__" / f"{source.stem}.cpython-313.pyc"
    if not pyc.exists():
        raise FileNotFoundError(f"missing bytecode for {source}: {pyc}")
    globals_dict["__file__"] = str(source)
    exec(marshal.loads(pyc.read_bytes()[16:]), globals_dict)
