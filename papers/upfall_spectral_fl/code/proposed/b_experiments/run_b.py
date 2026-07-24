"""B 系列实验独立训练入口（不影响 run.py / md_train.py）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
TOOLS_DIR = CODE_DIR.parent / "tools"
B_DIR = Path(__file__).resolve().parent
for p in (str(CODE_DIR), str(TOOLS_DIR), str(B_DIR)):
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
from run import (
    TRAINER_VERSION,
    collect_fusion_stats,
    collect_spectral_grads,
    collect_spectral_params,
    load_samples,
    set_seed,
)

from b_experiments.fusion_models_b import B_VARIANTS
from b_experiments.md_train_b import (
    DISTILL_TEMPERATURE,
    LAMBDA_CROSS_MODAL,
    LAMBDA_DISTILL,
    LAMBDA_IMU,
    LAMBDA_PROTO_IMU,
    LAMBDA_PROTO_VIDEO,
    train_b_loop,
)


def main():
    parser = argparse.ArgumentParser(description="B 系列跨模态实验（B0/B1/B2 + MD）")
    parser.add_argument("--phase", default="b_cross_modal")
    parser.add_argument("--protocol", choices=["dev", "final"], default="dev")
    parser.add_argument("--task", choices=["multiclass", "binary"], default="multiclass")
    parser.add_argument("--variant", choices=sorted(B_VARIANTS), default="B0MD")
    parser.add_argument("--algorithm", choices=["centralized", "fedavg", "fedprox"], default="fedavg")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--clients-per-round", type=int, default=CLIENTS_PER_ROUND)
    parser.add_argument("--fedprox-mu", type=float, default=FEDPROX_MU)
    parser.add_argument("--modality-dropout-p", type=float, default=None)
    parser.add_argument("--lambda-imu", type=float, default=LAMBDA_IMU)
    parser.add_argument("--lambda-distill", type=float, default=LAMBDA_DISTILL)
    parser.add_argument("--lambda-proto-imu", type=float, default=LAMBDA_PROTO_IMU)
    parser.add_argument("--lambda-proto-video", type=float, default=LAMBDA_PROTO_VIDEO)
    parser.add_argument("--lambda-cross-modal", type=float, default=LAMBDA_CROSS_MODAL)
    parser.add_argument("--distill-temperature", type=float, default=DISTILL_TEMPERATURE)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    helpers = {
        "load_samples": load_samples,
        "set_seed": set_seed,
        "collect_fusion_stats": collect_fusion_stats,
        "collect_spectral_params": collect_spectral_params,
        "collect_spectral_grads": collect_spectral_grads,
        "PROTOCOL_DEV": PROTOCOL_DEV,
        "PROTOCOL_FINAL": PROTOCOL_FINAL,
        "ALL_SUBJECTS": ALL_SUBJECTS,
        "NUM_CLASSES_MULTICLASS": NUM_CLASSES_MULTICLASS,
        "NUM_CLASSES_BINARY": NUM_CLASSES_BINARY,
        "TRAINER_VERSION": TRAINER_VERSION,
    }
    train_b_loop(args, helpers)


if __name__ == "__main__":
    main()
