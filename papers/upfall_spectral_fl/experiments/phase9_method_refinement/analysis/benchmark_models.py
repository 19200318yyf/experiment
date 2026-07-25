"""Measure parameter storage and batch-1 inference latency on the execution server."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import torch

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
PROPOSED = WORKSPACE / "code" / "proposed"
if str(PROPOSED) not in sys.path:
    sys.path.insert(0, str(PROPOSED))

from fusion_models import build_fusion_model  # noqa: E402

METHODS = {
    "a1l": ("A1L", "时域门控融合"),
    "a4pl": ("A4PL", "普通直接频域注入"),
    "a4ln": ("A4LN", "归一化直接频域注入"),
    "a4l": ("A4L", "受控频域残差"),
    "a4plu": ("A4PLU", "未归一化复交叉频谱"),
    "a4plr": ("A4PLR", "归一化交叉频谱仅实部"),
    "imul": ("IMUL", "仅惯性模态"),
    "videol": ("VIDEOL", "仅视觉模态"),
}


def latency_ms(model: torch.nn.Module, device: torch.device, repeats: int) -> float:
    model = model.to(device).eval()
    imu = torch.randn(1, 100, 6, device=device)
    camera = torch.randn(1, 32, 1280, device=device)
    with torch.inference_mode():
        for _ in range(30):
            model(imu, camera)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            model(imu, camera)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0 / repeats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PHASE / "generated")
    parser.add_argument("--repeats", type=int, default=200)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for method, (variant, name) in METHODS.items():
        model = build_fusion_model(variant, 11)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        row = {
            "method": method,
            "method_name": name,
            "trainable_parameters": params,
            "fp32_parameter_storage_mib": params * 4 / (1024 ** 2),
            "cpu_latency_ms": latency_ms(model, torch.device("cpu"), args.repeats),
            "gpu_latency_ms": None,
        }
        if torch.cuda.is_available():
            row["gpu_latency_ms"] = latency_ms(
                build_fusion_model(variant, 11), torch.device("cuda"), args.repeats,
            )
        rows.append(row)

    payload = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "batch_size": 1,
            "warmup_iterations": 30,
            "measurement_iterations": args.repeats,
        },
        "models": rows,
    }
    (args.output_dir / "complexity_profile.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    with (args.output_dir / "complexity_profile.csv").open(
        "w", encoding="utf-8-sig", newline="",
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
