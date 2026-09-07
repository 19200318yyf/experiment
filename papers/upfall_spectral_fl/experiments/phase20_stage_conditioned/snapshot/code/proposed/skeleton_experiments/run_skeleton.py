"""骨架 + IMU 实验独立训练入口（不影响 run.py / run_b.py）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = CODE_DIR.parent / "tools"
SK_DIR = Path(__file__).resolve().parent
for p in (str(CODE_DIR), str(TOOLS_DIR), str(SK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from constants import (
    ALL_SUBJECTS,
    BATCH_SIZE,
    CLIENTS_PER_ROUND,
    FEDPROX_MU,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    NUM_CLASSES_BINARY,
    NUM_CLASSES_MULTICLASS,
)
from paths import PROTOCOL_DEV, PROTOCOL_FINAL
from run import TRAINER_VERSION, set_seed

from skeleton_experiments.fusion_models_skeleton import S_VARIANTS
from skeleton_experiments.md_train_skeleton import train_skeleton_loop


def main():
    parser = argparse.ArgumentParser(description="骨架 + IMU 频域融合实验（S0–S4）")
    parser.add_argument("--phase", default="skeleton_fusion")
    parser.add_argument("--protocol", choices=["dev", "final"], default="dev")
    parser.add_argument("--task", choices=["multiclass", "binary"], default="multiclass")
    parser.add_argument("--variant", choices=sorted(S_VARIANTS), default="S0IMU")
    parser.add_argument("--algorithm", choices=["centralized", "fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--clients-per-round", type=int, default=CLIENTS_PER_ROUND)
    parser.add_argument("--fedprox-mu", type=float, default=FEDPROX_MU)
    parser.add_argument("--modality-dropout-p", type=float, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    helpers = {
        "set_seed": set_seed,
        "PROTOCOL_DEV": PROTOCOL_DEV,
        "PROTOCOL_FINAL": PROTOCOL_FINAL,
        "ALL_SUBJECTS": ALL_SUBJECTS,
        "NUM_CLASSES_MULTICLASS": NUM_CLASSES_MULTICLASS,
        "NUM_CLASSES_BINARY": NUM_CLASSES_BINARY,
        "TRAINER_VERSION": TRAINER_VERSION,
    }
    train_skeleton_loop(args, helpers)


if __name__ == "__main__":
    main()
