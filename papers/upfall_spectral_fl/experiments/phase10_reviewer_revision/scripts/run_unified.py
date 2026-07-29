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

from revision.unified_runner import METHODS, RunnerConfig, run_unified_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 10 unified federation baselines")
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--task", choices=["binary", "multiclass"], required=True)
    parser.add_argument("--variant", default="A4L")
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--eval-split", choices=["val", "test"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--clients-per-round", type=int, default=12)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="sgd")
    parser.add_argument("--fedprox-mu", type=float, default=0.01)
    parser.add_argument("--run-profile", required=True)
    parser.add_argument("--spectral-num-segments", type=int, default=4)
    parser.add_argument("--spectral-fft-length", type=int, default=None)
    parser.add_argument("--spectral-window", choices=["rectangular", "hann", "hamming"], default="rectangular")
    parser.add_argument("--spectral-drop-dc", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PHASE / "runs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    config = RunnerConfig(
        method=args.method,
        task=args.task,
        variant=args.variant,
        protocol_dir=str(args.protocol_dir),
        eval_split=args.eval_split,
        seed=args.seed,
        rounds=args.rounds,
        batch_size=args.batch_size,
        local_epochs=args.local_epochs,
        learning_rate=args.lr,
        clients_per_round=args.clients_per_round,
        optimizer=args.optimizer,
        fedprox_mu=args.fedprox_mu,
        run_profile=args.run_profile,
        spectral_num_segments=args.spectral_num_segments,
        spectral_fft_length=args.spectral_fft_length,
        spectral_window=args.spectral_window,
        spectral_keep_dc=not args.spectral_drop_dc,
    )
    run_unified_experiment(config, args.output_dir, quiet=args.quiet)


if __name__ == "__main__":
    main()
