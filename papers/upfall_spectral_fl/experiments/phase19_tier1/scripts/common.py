#!/usr/bin/env python3
"""Shared paths and queue helpers for Phase19 first-tier evidence-chain runs."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
P17_COMMON = PHASE.parent / "phase17_supplement_200" / "scripts" / "common.py"

_spec = importlib.util.spec_from_file_location("phase17_common", P17_COMMON)
if _spec is None or _spec.loader is None:
    raise ImportError(f"cannot load {P17_COMMON}")
_p17 = importlib.util.module_from_spec(_spec)
sys.modules["phase17_common"] = _p17
_spec.loader.exec_module(_p17)

DATA = _p17.DATA
HEADER = _p17.HEADER
PHASE15 = _p17.PHASE15
REPO = _p17.REPO
SEEDS = _p17.SEEDS
optional_int = _p17.optional_int
setup_import_paths = _p17.setup_import_paths
write_queue = _p17.write_queue


def o2_row(*args, rounds: int = 200, local_epochs: int = 3, **kwargs) -> dict[str, str]:
    row = _p17.o2_row(*args, **kwargs)
    row["rounds"] = str(rounds)
    row["local_epochs"] = str(local_epochs)
    return row
