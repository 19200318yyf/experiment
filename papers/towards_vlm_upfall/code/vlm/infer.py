"""VLM 零样本 / checkpoint 推理入口。"""
from __future__ import annotations

import random

from tqdm import tqdm

from data.upfall_video_dataset import build_samples, load_event_frames
from eval.metrics import evaluate_predictions
from vlm.backends import HeuristicBackend, create_backend_with_fallback
from vlm.prompts import prompt_for_task
from vlm.response_parser import parse_response


def _derangement(n: int, rng: random.Random) -> list[int]:
    """生成长度 n 的错排（perm[i] != i）。"""
    if n <= 1:
        return list(range(n))
    for _ in range(1000):
        perm = list(range(n))
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm
    # 回退：简单循环移位
    return [(i + 1) % n for i in range(n)]


def run_inference(
    method: str,
    task: str,
    split: str = "val",
    checkpoint: str | None = None,
    max_samples: int | None = None,
    max_frames: int = 32,
    input_frames: int = 1,
    device: str | None = None,
    allow_heuristic_fallback: bool = False,
    quiet: bool = False,
) -> tuple[list[dict], dict, dict]:
    prompt = prompt_for_task(task)
    samples = build_samples(split=split, task=task, max_samples=max_samples)
    backend = create_backend_with_fallback(
        method,
        checkpoint=checkpoint,
        device=device,
        allow_heuristic_fallback=allow_heuristic_fallback,
        input_frames=input_frames,
    )
    backend_info = {
        "backend_class": type(backend).__name__,
        "heuristic_fallback": isinstance(backend, HeuristicBackend) and method != "heuristic_vlm",
        "input_frames": input_frames,
        "max_frames": max_frames,
    }

    predictions: list[dict] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    parse_fail = 0

    iterator = samples if quiet else tqdm(samples, desc=f"infer {method} {task}")
    for sample in iterator:
        frames = load_event_frames(sample, max_frames=max_frames)
        try:
            raw = backend.generate(frames, prompt)
        except Exception as exc:  # noqa: BLE001
            raw = f"<error>{exc}</error>"
        parsed = parse_response(raw, task)
        label = int(sample["label"])
        y_true.append(label)
        if parsed is None:
            parse_fail += 1
            pred = 0
        else:
            pred = int(parsed)
        y_pred.append(pred)
        predictions.append(
            {
                "event_id": sample["event_id"],
                "activity": sample["activity"],
                "label": label,
                "pred": pred,
                "parse_ok": parsed is not None,
                "raw_response": raw,
            }
        )

    metrics = evaluate_predictions(y_true, y_pred, task=task)
    n = len(predictions)
    metrics["parse_fail_rate"] = (parse_fail / n) if n else 0.0
    metrics["parse_fail_count"] = parse_fail
    backend_info["parse_fail_rate"] = metrics["parse_fail_rate"]
    return predictions, metrics, backend_info


def run_inference_shuffled_frames(
    method: str,
    task: str,
    split: str = "val",
    checkpoint: str | None = None,
    max_samples: int | None = None,
    max_frames: int = 32,
    input_frames: int = 1,
    shuffle_seed: int = 42,
    device: str | None = None,
    allow_heuristic_fallback: bool = False,
    quiet: bool = False,
) -> tuple[list[dict], dict, dict]:
    """Sanity：每个样本使用另一事件的视频帧，标签仍用原事件。"""
    prompt = prompt_for_task(task)
    samples = build_samples(split=split, task=task, max_samples=max_samples)
    backend = create_backend_with_fallback(
        method,
        checkpoint=checkpoint,
        device=device,
        allow_heuristic_fallback=allow_heuristic_fallback,
        input_frames=input_frames,
    )
    backend_info = {
        "backend_class": type(backend).__name__,
        "heuristic_fallback": isinstance(backend, HeuristicBackend) and method != "heuristic_vlm",
        "input_frames": input_frames,
        "max_frames": max_frames,
        "sanity": "shuffled_frame_event",
        "shuffle_seed": shuffle_seed,
    }

    rng = random.Random(shuffle_seed)
    perm = _derangement(len(samples), rng)
    frame_cache: dict[str, list] = {}

    predictions: list[dict] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    parse_fail = 0

    iterator = samples if quiet else tqdm(samples, desc=f"shuffled {method} {task}")
    for i, sample in enumerate(iterator):
        donor = samples[perm[i]]
        if donor["event_id"] not in frame_cache:
            frame_cache[donor["event_id"]] = load_event_frames(donor, max_frames=max_frames)
        frames = frame_cache[donor["event_id"]]
        try:
            raw = backend.generate(frames, prompt)
        except Exception as exc:  # noqa: BLE001
            raw = f"<error>{exc}</error>"
        parsed = parse_response(raw, task)
        label = int(sample["label"])
        y_true.append(label)
        if parsed is None:
            parse_fail += 1
            pred = 0
        else:
            pred = int(parsed)
        y_pred.append(pred)
        predictions.append(
            {
                "event_id": sample["event_id"],
                "donor_event_id": donor["event_id"],
                "activity": sample["activity"],
                "label": label,
                "pred": pred,
                "parse_ok": parsed is not None,
                "raw_response": raw,
            }
        )

    metrics = evaluate_predictions(y_true, y_pred, task=task)
    n = len(predictions)
    metrics["parse_fail_rate"] = (parse_fail / n) if n else 0.0
    metrics["parse_fail_count"] = parse_fail
    backend_info["parse_fail_rate"] = metrics["parse_fail_rate"]
    return predictions, metrics, backend_info
