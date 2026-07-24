"""Towards VLM UPFall 统一 CLI。"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

CODE = Path(__file__).resolve().parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    LABEL_SCHEMA_V2,
    PHASE0_RUNS_DIR,
    PHASE1_RUNS_DIR,
    PHASE2_RUNS_DIR,
    PHASE3_RUNS_DIR,
    PHASE4_RUNS_DIR,
    POSITIVE_LABEL_V2,
    REPRO_MODE,
    SEEDS_SFT,
    runs_dir_for_tier,
)
from vlm.infer import run_inference  # noqa: E402
from vlm.frame_utils import default_input_frames  # noqa: E402
from vlm.train_sft import sft_checkpoint_dir, train_sft  # noqa: E402
from data.sft_naming import ASSISTANT_MODES  # noqa: E402

ZEROSHOT_METHODS = ("qwen2vl_zeroshot", "minicpm_v26_zeroshot", "action_r1_official_zeroshot")
SFT_METHODS = ("qwen2vl_sft_upfall", "minicpm_sft_upfall", "action_sft_upfall")


def _backbone_name(method: str) -> str:
    if "minicpm" in method:
        return "minicpm_v26"
    if "action" in method:
        return "humanomni_action"
    return "qwen2vl_2b"


def _resolve_runs_dir(tier: str, task: str, smoke: bool) -> Path:
    if tier == "adapted_sft":
        return PHASE3_RUNS_DIR if task == "binary" else PHASE4_RUNS_DIR
    if smoke:
        return PHASE0_RUNS_DIR
    if task == "multiclass":
        return PHASE2_RUNS_DIR
    return PHASE1_RUNS_DIR


def _run_tag(method: str, tier: str, task: str, seed: int | None, smoke: bool) -> str:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    seed_part = f"_s{seed}" if seed is not None and tier == "adapted_sft" else ""
    smoke_part = "_smoke" if smoke else ""
    return f"{stamp}_{method}_{tier}_participating_{task}{seed_part}{smoke_part}"


def save_run(
    run_dir: Path,
    *,
    method: str,
    tier: str,
    task: str,
    seed: int | None,
    checkpoint: str | None,
    caption_source: str | None,
    predictions: list[dict],
    metrics: dict,
    extra_config: dict | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "method": method,
        "tier": tier,
        "task": task,
        "eval_protocol": "participating",
        "protocol": "protocol_dev_v2_fallpos",
        "label_schema": LABEL_SCHEMA_V2,
        "positive_label": POSITIVE_LABEL_V2,
        "repro_mode": REPRO_MODE,
        "backbone": _backbone_name(method),
        "checkpoint": checkpoint,
        "caption_source": caption_source,
        "seed": seed,
        **(extra_config or {}),
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "method": method,
                "tier": tier,
                "task": task,
                "label_schema": LABEL_SCHEMA_V2,
                "val_metrics": metrics,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    with open(run_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Towards VLM UPFall 实验")
    parser.add_argument("--tier", choices=["zeroshot", "adapted_sft", "smoke"], default="zeroshot")
    parser.add_argument("--method", required=True)
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train", action="store_true", help="SFT 训练后再评估")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--caption-source", default="template_v1", choices=["template_v1", "gemini_v1"])
    parser.add_argument(
        "--assistant-mode",
        choices=list(ASSISTANT_MODES),
        default="template_thinking",
        help="SFT assistant 目标格式（template_thinking / answer_only）",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=32, help="从视频加载的最大帧数")
    parser.add_argument("--input-frames", type=int, default=None, help="送入 VLM 的帧数（默认 qwen=1, minicpm=8）")
    parser.add_argument("--sft-epochs", type=int, default=3)
    parser.add_argument("--sft-lr", type=float, default=2e-5)
    parser.add_argument(
        "--class-weight",
        default=None,
        choices=["balanced", "fall_focus"],
        help="SFT 类别加权（fall_focus：强化跌倒类/难类）",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--heuristic-fallback", action="store_true", help="VLM 下载失败时回退启发式后端")
    parser.add_argument("--use-heuristic", action="store_true", help="强制使用启发式后端（离线冒烟）")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    tier = "zeroshot" if args.tier == "smoke" else args.tier
    smoke = args.smoke or args.tier == "smoke"
    if smoke and args.max_samples is None:
        args.max_samples = 4

    if args.input_frames is None:
        args.input_frames = default_input_frames(args.method)

    seed = args.seed
    if tier == "adapted_sft" and seed is None:
        seed = 42

    checkpoint = args.checkpoint
    if tier == "adapted_sft" and args.train:
        try:
            ckpt_out = Path(args.output_dir) if args.output_dir else None
            checkpoint = str(
                train_sft(
                    args.method,
                    args.task,
                    seed=seed or 42,
                    caption_source=args.caption_source,
                    assistant_mode=args.assistant_mode,
                    epochs=args.sft_epochs,
                    lr=args.sft_lr,
                    max_frames=args.max_frames,
                    input_frames=args.input_frames,
                    max_samples=args.max_samples if smoke else None,
                    output_dir=ckpt_out,
                    quiet=args.quiet,
                    class_weight=args.class_weight,
                )
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[警告] SFT 训练失败，将仅做推理评估: {exc}")
            checkpoint = None
    elif tier == "adapted_sft" and checkpoint is None and seed is not None:
        auto_ckpt = sft_checkpoint_dir(
            args.method,
            args.task,
            seed,
            args.input_frames,
            args.assistant_mode,
            args.caption_source,
            class_weight=args.class_weight,
        )
        legacy_ckpt = CHECKPOINTS_DIR / f"{args.method}_{args.task}_s{seed}"
        if auto_ckpt.is_dir():
            checkpoint = str(auto_ckpt)
        elif (
            legacy_ckpt.is_dir()
            and args.input_frames == 1
            and args.assistant_mode == "template_thinking"
            and args.caption_source == "template_v1"
        ):
            checkpoint = str(legacy_ckpt)

    if args.use_heuristic:
        args.method = "heuristic_vlm"

    predictions, metrics, backend_info = run_inference(
        method=args.method,
        task=args.task,
        split="val",
        checkpoint=checkpoint,
        max_samples=args.max_samples,
        max_frames=args.max_frames,
        input_frames=args.input_frames,
        allow_heuristic_fallback=args.heuristic_fallback or (smoke and tier != "adapted_sft"),
        quiet=args.quiet,
    )

    runs_root = Path(args.output_dir) if args.output_dir else _resolve_runs_dir(tier, args.task, smoke)
    tag = _run_tag(args.method, tier, args.task, seed, smoke)
    run_dir = runs_root / tag
    save_run(
        run_dir,
        method=args.method,
        tier=tier,
        task=args.task,
        seed=seed,
        checkpoint=checkpoint,
        caption_source=args.caption_source if tier == "adapted_sft" else None,
        predictions=predictions,
        metrics=metrics,
        extra_config={
            "smoke": smoke,
            "max_samples": args.max_samples,
            "max_frames": args.max_frames,
            "input_frames": args.input_frames,
            "assistant_mode": args.assistant_mode if tier == "adapted_sft" else None,
            "class_weight": args.class_weight if tier == "adapted_sft" else None,
            **backend_info,
        },
    )
    print(json.dumps({"run_dir": str(run_dir), "val_metrics": metrics}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
