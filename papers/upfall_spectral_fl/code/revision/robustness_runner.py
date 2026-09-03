"""Evaluation-only robustness suite for trained Phase 10 checkpoints."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.common.metrics import compute_metrics
from baselines.common.task_config import resolve_task
from fusion_models import build_fusion_model
from revision.robustness import add_awgn_at_snr, deterministic_missing_mask, shift_sequence, zero_missing_samples
from revision.unified_runner import Phase10Dataset, load_samples, phase10_collate


MISSING_RATES = (0.25, 0.50, 0.75, 1.00)
SNR_LEVELS_DB = (20.0, 10.0, 5.0)
TIME_OFFSETS = (-8, -4, -2, 0, 2, 4, 8)


def stable_event_seed(base_seed: int, event_id: str, condition: str) -> int:
    digest = hashlib.sha256(f"{base_seed}|{event_id}|{condition}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _spectral_options(config: dict) -> dict:
    return {
        "num_segments": int(config.get("spectral_num_segments") or 4),
        "spectral_fft_length": config.get("spectral_fft_length"),
        "spectral_window": config.get("spectral_window") or "rectangular",
        "spectral_keep_dc": bool(config.get("spectral_keep_dc", True)),
    }


def load_trained_model(
    run_dir: Path,
    device: torch.device,
    checkpoint_names: tuple[str, ...] | None = None,
) -> tuple[torch.nn.Module, dict]:
    config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
    task = resolve_task(config["task"])
    model = build_fusion_model(
        config.get("variant", "A4L"),
        int(task["num_classes"]),
        spectral_options=_spectral_options(config),
    ).to(device)
    names = checkpoint_names or ("round50_checkpoint.pt", "model.pt", "best_model.pt")
    checkpoint_path = next((run_dir / name for name in names if (run_dir / name).exists()), None)
    if checkpoint_path is None:
        raise FileNotFoundError(f"checkpoint not found in {run_dir}")
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    config["_loaded_checkpoint"] = str(checkpoint_path)
    return model, config


def _evaluate_condition(
    model,
    loader,
    device,
    *,
    num_classes: int,
    label_meta: dict,
    condition: str,
    value: float | int | None,
    missing_events: set[str] | None,
    seed: int,
) -> tuple[dict, list[dict]]:
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[list[float]] = []
    predictions: list[dict] = []
    with torch.no_grad():
        for imu, camera, labels, clients, event_ids in loader:
            imu = imu.to(device)
            camera = camera.to(device)
            if condition == "imu_missing":
                mask = torch.tensor([event_id in missing_events for event_id in event_ids], dtype=torch.bool)
                imu = zero_missing_samples(imu, mask)
            elif condition == "video_missing":
                mask = torch.tensor([event_id in missing_events for event_id in event_ids], dtype=torch.bool)
                camera = zero_missing_samples(camera, mask)
            elif condition in ("imu_noise", "video_noise"):
                target = imu if condition == "imu_noise" else camera
                corrupted = []
                for index, event_id in enumerate(event_ids):
                    noise_seed = stable_event_seed(seed, event_id, f"{condition}_{value}")
                    corrupted.append(add_awgn_at_snr(target[index:index + 1], float(value), noise_seed))
                target = torch.cat(corrupted, dim=0)
                if condition == "imu_noise":
                    imu = target
                else:
                    camera = target
            elif condition == "time_shift":
                camera = shift_sequence(camera, int(value), time_dim=1)
            elif condition != "clean":
                raise ValueError(f"unknown robustness condition: {condition}")

            logits = model(imu, camera)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            outputs = logits.argmax(dim=1).cpu().tolist()
            truths = labels.tolist()
            y_true.extend(truths)
            y_pred.extend(outputs)
            probabilities.extend(probs.tolist())
            for event_id, client_id, truth, output, prob in zip(
                event_ids, clients.tolist(), truths, outputs, probs.tolist()
            ):
                predictions.append({
                    "event_id": event_id,
                    "client_id": int(client_id),
                    "true_label": int(truth),
                    "pred_label": int(output),
                    "probabilities": prob,
                })
    metrics = compute_metrics(
        y_true,
        y_pred,
        np.asarray(probabilities),
        num_classes=num_classes,
        label_meta=label_meta,
    )
    return metrics, predictions


def _retention(metrics: dict, clean: dict) -> dict:
    result = {}
    for key in ("accuracy", "macro_f1", "fall_recall"):
        value = metrics.get(key)
        baseline = clean.get(key)
        if value is not None and baseline not in (None, 0):
            result[f"{key}_retention_percent"] = 100.0 * float(value) / float(baseline)
            result[f"{key}_drop_points"] = float(baseline) - float(value)
    return result


def run_robustness_suite(
    run_dir: Path,
    protocol_dir: Path,
    eval_split: str,
    output_dir: Path,
    batch_size: int = 16,
    checkpoint_names: tuple[str, ...] | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config = load_trained_model(run_dir, device, checkpoint_names=checkpoint_names)
    task = resolve_task(config["task"])
    label_meta = {key: value for key, value in task.items() if key != "num_classes"}
    samples = load_samples(protocol_dir, eval_split)
    loader = DataLoader(
        Phase10Dataset(samples, task["label_key"]),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=phase10_collate,
    )
    seed = int(config["seed"])
    event_ids = [str(sample.get("event_id", index)) for index, sample in enumerate(samples)]
    conditions: dict[str, dict] = {}
    clean, clean_predictions = _evaluate_condition(
        model,
        loader,
        device,
        num_classes=int(task["num_classes"]),
        label_meta=label_meta,
        condition="clean",
        value=None,
        missing_events=None,
        seed=seed,
    )
    conditions["clean"] = {"metrics": clean, "retention": _retention(clean, clean)}

    for modality in ("imu", "video"):
        for rate in MISSING_RATES:
            mask = deterministic_missing_mask(len(samples), rate, seed + (1000 if modality == "imu" else 2000))
            missing_events = {event_ids[index] for index in torch.where(mask)[0].tolist()}
            condition = f"{modality}_missing"
            metrics, _ = _evaluate_condition(
                model,
                loader,
                device,
                num_classes=int(task["num_classes"]),
                label_meta=label_meta,
                condition=condition,
                value=rate,
                missing_events=missing_events,
                seed=seed,
            )
            conditions[f"{condition}_{int(rate * 100)}"] = {
                "value": rate,
                "metrics": metrics,
                "retention": _retention(metrics, clean),
            }

    for modality in ("imu", "video"):
        for snr in SNR_LEVELS_DB:
            condition = f"{modality}_noise"
            metrics, _ = _evaluate_condition(
                model,
                loader,
                device,
                num_classes=int(task["num_classes"]),
                label_meta=label_meta,
                condition=condition,
                value=snr,
                missing_events=None,
                seed=seed,
            )
            conditions[f"{condition}_{int(snr)}db"] = {
                "value_db": snr,
                "metrics": metrics,
                "retention": _retention(metrics, clean),
            }

    for offset in TIME_OFFSETS:
        metrics, _ = _evaluate_condition(
            model,
            loader,
            device,
            num_classes=int(task["num_classes"]),
            label_meta=label_meta,
            condition="time_shift",
            value=offset,
            missing_events=None,
            seed=seed,
        )
        conditions[f"time_shift_{offset:+d}"] = {
            "offset": offset,
            "metrics": metrics,
            "retention": _retention(metrics, clean),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "source_run": str(run_dir),
        "run_profile": config.get("run_profile"),
        "method": config.get("method"),
        "variant": config.get("variant"),
        "optimizer": config.get("optimizer"),
        "learning_rate": config.get("learning_rate"),
        "protocol_dir": str(protocol_dir),
        "eval_split": eval_split,
        "seed": seed,
        "task": config["task"],
        "checkpoint": config.get("_loaded_checkpoint"),
        "conditions": conditions,
    }
    (output_dir / "robustness_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "clean_predictions.json").write_text(
        json.dumps(clean_predictions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload
