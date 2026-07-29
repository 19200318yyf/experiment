"""phase5 统一训练入口。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
TOOLS = CODE / "tools"
for p in (str(CODE), str(TOOLS), str(CODE / "baselines"), str(CODE / "proposed")):
    if p not in sys.path:
        sys.path.insert(0, p)

from paths import (
    DATA_DIR,
    PHASE5_RUNS_DIR,
    PHASE6_614_RUNS_DIR,
    PHASE7_UNIFIED_RUNS_DIR,
    PROTOCOL_CANONICAL_FINAL,
    PROTOCOL_DEV,
    PROTOCOL_DEV_V2,
    CORRECTED_CS_RUNS_DIR,
    RUN_PROFILE_QCV_NORM,
    RUN_PROFILE_QCV_NORM_FINAL,
    RUN_PROFILE_R5MLP_V2FP,
    RUN_PROFILE_R50LIN_DEVV1,
    RUN_PROFILE_UNIFIED,
    heldout_protocol_dir,
)  # noqa: E402


def _resolve_protocol_dir(eval_protocol: str, fold: int | None) -> Path:
    if eval_protocol in ("participating", "dev"):
        return DATA_DIR / PROTOCOL_DEV_V2
    if eval_protocol == "dev_v1":
        return DATA_DIR / PROTOCOL_DEV
    if eval_protocol == "final_v2":
        return DATA_DIR / PROTOCOL_CANONICAL_FINAL
    if eval_protocol in ("heldout_b0", "heldout_b1"):
        if fold is None:
            raise ValueError(f"{eval_protocol} 需要 --fold 0..4")
        return DATA_DIR / heldout_protocol_dir(eval_protocol, fold)
    raise ValueError(f"未知协议: {eval_protocol}")


def main():
    parser = argparse.ArgumentParser(description="phase5 基线训练")
    proposed_methods = [
        "a0", "a0l", "a1", "a1l", "a1li", "a2", "a2l", "a3", "a3l", "a4", "a4l",
        "a4fc", "a4nd", "a4nc", "a4nh", "a4ho", "a4pl", "a4plu", "a4plr", "a4ln", "a4nr",
        "imu", "imul", "video", "viol",
    ]
    parser.add_argument("--method", required=True, choices=[
        "fedavg", "fedper", "mfedmc_nn", "mfedmc_rf", "fdarn", "mcarn",
        "tcn", "transformer", "tcnte", "tcnte_focal",
        "tcnte_imu_concat", "tcnte_imu_gate",
        "tinycfl_v0", "tinycfl_v1", "tinycfl_v2", "tinycfl_full",
        *proposed_methods,
    ])
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary",
                        help="binary=二分类(Fall/ADL); multiclass=11类活动")
    parser.add_argument("--eval-protocol", default="participating",
                        choices=["participating", "dev", "dev_v1", "final_v2", "heldout_b0", "heldout_b1"])
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--protocol-dir", default=None)
    parser.add_argument("--run-profile", default=None,
                        help="run 目录后缀标签，如 r5mlp_v2fp / r50lin_devv1")
    parser.add_argument("--primary-metric", default="auto",
                        choices=["auto", "accuracy", "macro_f1"],
                        help="选模主指标；614 复现 11 类用 accuracy")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--input-mode", choices=["xy", "xyv"], default="xyv")
    parser.add_argument("--eval-robustness", action="store_true",
                        help="Proposed：在 val 上评估 video missing 0/20/50/100%%")
    parser.add_argument("--eval-imu-missing", action="store_true",
                        help="Proposed：在 val 上评估 IMU missing 0/20/50/100%%")
    parser.add_argument("--client-modality-ratio", action="store_true",
                        help="启用客户端级模态异构（40/30/30）")
    parser.add_argument("--sample-visual-missing-rate", type=float, default=0.0)
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--frontend-ckpt-dir", default=None)
    parser.add_argument("--spectral-num-segments", type=int, default=4)
    parser.add_argument("--spectral-fft-length", type=int, default=None)
    parser.add_argument("--spectral-window", choices=["rectangular", "hann", "hamming"], default="rectangular")
    parser.add_argument("--spectral-drop-dc", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    out = Path(args.output_dir) if args.output_dir else PHASE5_RUNS_DIR
    proto = Path(args.protocol_dir) if args.protocol_dir else _resolve_protocol_dir(args.eval_protocol, args.fold)
    task = args.task
    run_profile = args.run_profile
    if run_profile is None and args.eval_protocol == "dev_v1":
        run_profile = RUN_PROFILE_R50LIN_DEVV1
    elif run_profile is None and args.rounds >= 50 and args.eval_protocol in ("participating", "dev"):
        run_profile = RUN_PROFILE_UNIFIED
    elif run_profile is None:
        run_profile = RUN_PROFILE_R5MLP_V2FP
    if args.output_dir is None:
        if run_profile == RUN_PROFILE_R50LIN_DEVV1:
            out = PHASE6_614_RUNS_DIR
        elif run_profile == RUN_PROFILE_UNIFIED:
            out = PHASE7_UNIFIED_RUNS_DIR
        elif run_profile in (RUN_PROFILE_QCV_NORM, RUN_PROFILE_QCV_NORM_FINAL):
            out = CORRECTED_CS_RUNS_DIR
    primary_metric = args.primary_metric
    if primary_metric == "auto":
        if run_profile in (RUN_PROFILE_R50LIN_DEVV1, RUN_PROFILE_UNIFIED):
            primary_metric = "accuracy"
        elif task == "multiclass":
            primary_metric = "macro_f1"
        else:
            primary_metric = "accuracy"
    eval_protocol_tag = args.eval_protocol
    if args.eval_protocol in ("participating", "dev"):
        eval_protocol_tag = "participating_v2fp"
    elif args.eval_protocol == "dev_v1":
        eval_protocol_tag = "dev_v1"
    elif args.eval_protocol == "final_v2":
        eval_protocol_tag = "final_v2fp"
    held_out_eval = args.eval_protocol == "final_v2"

    if args.eval_protocol == "heldout_b0":
        from baselines.run_heldout import run_heldout_b0
        run_heldout_b0(
            args.method, args.fold or 0, task=task, seed=args.seed, rounds=args.rounds,
            batch_size=args.batch_size, local_epochs=args.local_epochs, lr=args.lr,
            output_dir=out, quiet=args.quiet,
        )
        return
    if args.eval_protocol == "heldout_b1":
        from baselines.run_heldout import run_heldout_b1
        run_heldout_b1(
            args.method, args.fold or 0, task=task, seed=args.seed, rounds=args.rounds,
            batch_size=args.batch_size, local_epochs=args.local_epochs, lr=args.lr,
            output_dir=out, quiet=args.quiet,
        )
        return

    if args.method in ("fedavg", "fedper"):
        from baselines.train_federated import run_federated_experiment
        run_federated_experiment(
            args.method, proto, task=task, seed=args.seed, rounds=args.rounds,
            batch_size=args.batch_size, local_epochs=args.local_epochs, lr=args.lr,
            output_dir=out, quiet=args.quiet, run_profile=run_profile,
        )
    elif args.method == "mfedmc_nn":
        from baselines.mfedmc.train_mfedmc import run_mfedmc_nn
        run_mfedmc_nn(
            proto, task=task, seed=args.seed, rounds=args.rounds, batch_size=args.batch_size,
            local_epochs=args.local_epochs, lr=args.lr, output_dir=out, quiet=args.quiet,
            use_client_modality_ratio=args.client_modality_ratio,
            sample_visual_missing_rate=args.sample_visual_missing_rate,
        )
    elif args.method == "mfedmc_rf":
        from baselines.mfedmc.train_mfedmc_rf import run_mfedmc_rf
        run_mfedmc_rf(proto, task=task, seed=args.seed, rounds=args.rounds, batch_size=args.batch_size,
                      local_epochs=args.local_epochs, lr=args.lr, output_dir=out, quiet=args.quiet)
    elif args.method == "fdarn":
        from baselines.fdarn.train_fdarn import run_fdarn
        mods = {i: ("imu" if i < 8 else "video") for i in range(15)}
        run_fdarn(proto, mods, task=task, seed=args.seed, rounds=args.rounds, batch_size=args.batch_size,
                  local_epochs=args.local_epochs, lr=args.lr, output_dir=out, quiet=args.quiet)
    elif args.method == "mcarn":
        from baselines.fdarn.train_fdarn import run_mcarn
        mods = {i: ("imu" if i < 8 else "video") for i in range(15)}
        run_mcarn(proto, mods, task=task, seed=args.seed, rounds=args.rounds, batch_size=args.batch_size,
                  local_epochs=args.local_epochs, lr=args.lr, output_dir=out, quiet=args.quiet)
    elif args.method in ("tcnte_imu_concat", "tcnte_imu_gate"):
        from baselines.tcnte.fusion_train import run_tcnte_imu_fusion
        fusion = "concat" if args.method.endswith("concat") else "gate"
        run_tcnte_imu_fusion(proto, fusion=fusion, task=task, seed=args.seed, epochs=args.epochs,
                             batch_size=args.batch_size, output_dir=out, run_profile=run_profile)
    elif args.method in ("tinycfl_v0", "tinycfl_v1", "tinycfl_v2", "tinycfl_full"):
        from baselines.tinycfl.train_tinycfl import run_tinycfl
        ckpt = Path(args.frontend_ckpt_dir) if args.frontend_ckpt_dir else None
        run_tinycfl(
            proto, args.method, task=task, seed=args.seed, rounds=args.rounds,
            batch_size=args.batch_size, local_epochs=args.local_epochs, lr=args.lr,
            optimizer=args.optimizer, frontend_ckpt_dir=ckpt, output_dir=out, quiet=args.quiet,
            run_profile=run_profile,
        )
    elif args.method in proposed_methods:
        from baselines.train_proposed import run_proposed_experiment
        variant = args.method.upper()
        if variant == "VIOL":
            variant = "VIDEOL"
        run_proposed_experiment(
            variant, proto, task=task, seed=args.seed, rounds=args.rounds,
            batch_size=args.batch_size, local_epochs=args.local_epochs, lr=args.lr,
            output_dir=out, quiet=args.quiet,
            sample_visual_missing_rate=args.sample_visual_missing_rate,
            eval_robustness=args.eval_robustness,
            eval_imu_robustness=args.eval_imu_missing,
            run_profile=run_profile,
            primary_metric=args.primary_metric,
            eval_protocol_tag=eval_protocol_tag,
            held_out_eval=held_out_eval,
            spectral_num_segments=args.spectral_num_segments,
            spectral_fft_length=args.spectral_fft_length,
            spectral_window=args.spectral_window,
            spectral_keep_dc=not args.spectral_drop_dc,
        )
    elif args.method in ("tcn", "transformer", "tcnte", "tcnte_focal"):
        from baselines.tcnte.train_central import run_tcnte_train
        variant = args.method.replace("tcnte_focal", "tcnte")
        if args.method == "tcn":
            variant = "tcn"
        elif args.method == "transformer":
            variant = "transformer"
        elif args.method == "tcnte":
            variant = "tcnte"
        run_tcnte_train(
            variant, proto, task=task, input_mode=args.input_mode, seed=args.seed,
            epochs=args.epochs, batch_size=args.batch_size, lr=1e-4,
            use_focal=(args.method == "tcnte_focal"), output_dir=out, quiet=args.quiet,
            run_profile=run_profile,
        )
    else:
        raise ValueError(args.method)


if __name__ == "__main__":
    main()
