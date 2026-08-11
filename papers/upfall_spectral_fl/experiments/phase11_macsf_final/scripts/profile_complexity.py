#!/usr/bin/env python3
"""Measure model-side parameter/storage/latency quantities only."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
for path in (CODE, CODE / "proposed"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
from fusion_models import build_fusion_model  # noqa: E402


def measure(variant: str, classes: int, repeats: int, device: str) -> dict:
    target = torch.device(device)
    model = build_fusion_model(variant, classes).to(target).eval()
    imu = torch.randn(1, 140, 6, device=target)
    camera = torch.randn(1, 32, 1280, device=target)
    with torch.no_grad():
        for _ in range(10): model(imu, camera)
        if target.type == "cuda": torch.cuda.synchronize(target)
        start = time.perf_counter()
        for _ in range(repeats): model(imu, camera)
        if target.type == "cuda": torch.cuda.synchronize(target)
    elapsed_ms = (time.perf_counter() - start) * 1000 / repeats
    params = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"variant": variant, "trainable_params": params, "fp32_storage_mib": params * 4 / 2**20, "device": device, "latency_ms": elapsed_ms}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["A1L", "A4PL"])
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=PHASE / "summaries" / "complexity.json")
    args = parser.parse_args()
    results = [measure(variant, 11, args.repeats, args.device) for variant in args.variants]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
