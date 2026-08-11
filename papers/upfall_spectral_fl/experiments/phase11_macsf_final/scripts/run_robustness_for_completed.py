#!/usr/bin/env python3
"""Run the fixed inference-only robustness grid for completed E1/E2 runs."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
EVALUATOR = Path(__file__).resolve().with_name("evaluate_robustness.py")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    candidates = []
    for done_path in sorted((PHASE / "runs").glob("*/DONE.json")):
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        if payload.get("status") == "DONE" and payload.get("stage") in {"E1", "E2"}:
            candidates.append((done_path.parent, payload))
    if args.require_complete and not candidates:
        raise SystemExit("no completed E1/E2 runs for E6")
    output_root = PHASE / "summaries" / "robustness"
    for run_dir, done in candidates:
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        target = output_root / run_dir.name
        if (target / "robustness_metrics.json").exists():
            continue
        protocol = REPO / "papers" / "upfall_spectral_fl" / "data" / done["config"]["protocol_dir"]
        command = [
            sys.executable, str(EVALUATOR), "--run-dir", str(run_dir),
            "--protocol-dir", str(protocol), "--eval-split", str(config["eval_split"]),
            "--output-dir", str(target),
        ]
        subprocess.run(command, cwd=REPO, check=True)
    print(f"E6 robustness complete for {len(candidates)} runs")


if __name__ == "__main__":
    main()
