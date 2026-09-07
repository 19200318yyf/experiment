"""B 系列视频缺失评估（独立于 run_video_missing_eval.py）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent.parent / "tools"
B_DIR = Path(__file__).resolve().parent
CODE_DIR = Path(__file__).resolve().parent.parent
for p in (str(CODE_DIR), str(TOOLS_DIR), str(B_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from b_experiments.fusion_models_b import B_VARIANTS, build_b_model
from run_video_missing_eval import (
    ALGORITHMS,
    BATCH_SIZE,
    MASK_SEEDS,
    MISSING_RATES,
    TRAIN_SEEDS,
    build_jobs,
    generate_all_masks,
    load_val_samples,
    run_single_eval,
)
from paths import EXPERIMENTS_DIR

# 覆盖 run_single_eval 中的 build_fusion_model
import run_video_missing_eval as _eval_mod

_eval_mod.build_fusion_model = build_b_model


def main():
    parser = argparse.ArgumentParser(description="B 系列样本级视频缺失评估")
    parser.add_argument("--generate-masks-only", action="store_true")
    parser.add_argument("--variant", choices=sorted(B_VARIANTS), default=None)
    parser.add_argument("--algorithm", choices=list(ALGORITHMS), default="fedavg")
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--missing-rate", type=float, default=None)
    parser.add_argument("--mask-seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default=None)
    parser.add_argument("--phase-ckpt", default="b_cross_modal")
    parser.add_argument("--phase-eval", default=None)
    parser.add_argument("--ckpt-type", choices=["default", "full", "robust"], default="robust")
    parser.add_argument("--variants", default=None, help="逗号分隔，如 B0MD,B1MD,B2MD")
    args = parser.parse_args()

    val_samples = load_val_samples()
    phase_eval = args.phase_eval or f"{args.phase_ckpt}_video_missing_robust"
    out_dir = EXPERIMENTS_DIR / phase_eval
    mask_dir = EXPERIMENTS_DIR / "phase3_video_missing" / "masks"

    generate_all_masks(val_samples, mask_dir)
    if args.generate_masks_only:
        return

    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.variants:
        variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    elif args.variant:
        variants = (args.variant,)
    else:
        variants = tuple(sorted(B_VARIANTS))

    algorithms = (args.algorithm,) if args.algorithm else ("fedavg",)
    train_seeds = (args.train_seed,) if args.train_seed is not None else TRAIN_SEEDS

    jobs = build_jobs(
        variants, algorithms, train_seeds,
        missing_rate=args.missing_rate,
        mask_seed=args.mask_seed,
    )

    total = len(jobs)
    for i, (variant, algorithm, train_seed, rate, mask_seed) in enumerate(jobs, 1):
        print(f"[B {i}/{total}] {variant} {algorithm} ts={train_seed} mr={rate:.0%} ms={mask_seed}")
        run_single_eval(
            variant, algorithm, train_seed, rate, mask_seed,
            mask_dir, out_dir, device, args.batch_size, val_samples,
            args.phase_ckpt, args.ckpt_type,
        )
    print(f"=== B 系列评估完成 {total} 项 ===")


if __name__ == "__main__":
    main()
