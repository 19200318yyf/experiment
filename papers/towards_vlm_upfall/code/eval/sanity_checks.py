"""VLM baseline sanity checks。"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from PIL import Image

CODE = Path(__file__).resolve().parents[2] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from paths import CHECKPOINTS_DIR, EXPERIMENTS_DIR  # noqa: E402
from vlm.backends import create_backend  # noqa: E402
from vlm.frame_utils import default_input_frames  # noqa: E402
from vlm.infer import run_inference, run_inference_shuffled_frames  # noqa: E402
from vlm.prompts import prompt_for_task  # noqa: E402
from vlm.response_parser import parse_response  # noqa: E402

SANITY_DIR = EXPERIMENTS_DIR / "sanity"


def blank_image_check(method: str, task: str, checkpoint: str | None, input_frames: int) -> dict:
    backend = create_backend(method, checkpoint=checkpoint, input_frames=input_frames)
    prompt = prompt_for_task(task)
    blank = Image.new("RGB", (224, 224), color=(128, 128, 128))
    frames = [blank] * max(input_frames, 1)
    raw = backend.generate(frames, prompt)
    pred = parse_response(raw, task)
    return {
        "check": "blank_image",
        "method": method,
        "task": task,
        "input_frames": input_frames,
        "checkpoint": checkpoint,
        "raw_response": raw[:500],
        "pred": pred,
        "parse_ok": pred is not None,
    }


def shuffled_frame_event_check(
    method: str,
    task: str,
    checkpoint: str | None,
    input_frames: int,
    max_samples: int | None = None,
    shuffle_seed: int = 42,
) -> dict:
    _, metrics, info = run_inference_shuffled_frames(
        method,
        task,
        checkpoint=checkpoint,
        max_samples=max_samples,
        input_frames=input_frames,
        shuffle_seed=shuffle_seed,
        quiet=True,
    )
    return {
        "check": "shuffled_frame_event",
        "method": method,
        "task": task,
        "input_frames": input_frames,
        "checkpoint": checkpoint,
        "shuffle_seed": shuffle_seed,
        "val_metrics": metrics,
        "backend_info": info,
    }


def main():
    parser = argparse.ArgumentParser(description="VLM sanity checks")
    parser.add_argument("--method", required=True)
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--input-frames", type=int, default=None)
    parser.add_argument("--checks", default="blank,shuffled", help="逗号分隔：blank,shuffled,infer_smoke")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--shuffle-seed", type=int, default=42)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    input_frames = args.input_frames or default_input_frames(args.method)
    check_list = [c.strip() for c in args.checks.split(",") if c.strip()]
    results: dict = {"method": args.method, "checks": []}

    if "blank" in check_list:
        results["checks"].append(
            blank_image_check(args.method, args.task, args.checkpoint, input_frames)
        )
    if "shuffled" in check_list:
        results["checks"].append(
            shuffled_frame_event_check(
                args.method,
                args.task,
                args.checkpoint,
                input_frames,
                max_samples=args.max_samples,
                shuffle_seed=args.shuffle_seed,
            )
        )
    if "infer_smoke" in check_list:
        _, metrics, info = run_inference(
            args.method,
            args.task,
            checkpoint=args.checkpoint,
            max_samples=args.max_samples or 4,
            input_frames=input_frames,
            quiet=True,
        )
        results["infer_smoke"] = {"metrics": metrics, "backend_info": info}

    SANITY_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.output) if args.output else SANITY_DIR / f"{stamp}_{args.method}_sanity.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\n已写入: {out}")


if __name__ == "__main__":
    main()
