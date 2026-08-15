#!/usr/bin/env python3
"""Inference-only robustness evaluator; training artifacts are never changed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
import sys

for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed", CODE / "revision"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate recorded robustness evaluations")
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--protocol-dir", type=Path)
    parser.add_argument("--eval-split", choices=["val", "test"], default="val")
    parser.add_argument("--input", type=Path, nargs="*")
    parser.add_argument("--output-dir", type=Path, default=PHASE / "summaries" / "robustness")
    parser.add_argument("--output", type=Path, default=PHASE / "summaries" / "robustness_summary.json")
    args = parser.parse_args()
    if args.run_dir:
        if args.protocol_dir is None:
            raise SystemExit("--protocol-dir is required with --run-dir")
        from robustness_runner import run_robustness_suite
        payload = run_robustness_suite(
            args.run_dir, args.protocol_dir, args.eval_split, args.output_dir
        )
        print(f"wrote robustness suite to {args.output_dir}; conditions={len(payload['conditions'])}")
        return
    if not args.input:
        raise SystemExit("provide --run-dir or --input")
    records = []
    for path in args.input:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records.append({"source": str(path), "metrics": payload})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output}; n={len(records)}")


if __name__ == "__main__":
    main()
