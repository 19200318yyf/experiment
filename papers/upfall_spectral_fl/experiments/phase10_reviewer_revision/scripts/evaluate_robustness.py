#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from revision.robustness_runner import run_robustness_suite


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation-only robustness suite")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--eval-split", choices=["val", "test"], required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run_robustness_suite(
        args.run_dir,
        args.protocol_dir,
        args.eval_split,
        args.output_dir,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()

