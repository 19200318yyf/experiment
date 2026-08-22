#!/usr/bin/env python3
"""Fail-fast checks before Phase16 external-method runs."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
DATA = REPO / "papers" / "upfall_spectral_fl" / "data"
for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from baselines.models_fed import FedAvgAttention  # noqa: E402
from fusion_models import build_fusion_model  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    queue = PHASE / "jobs" / "queue_all.txt"
    rows = list(csv.DictReader((line for line in queue.open(encoding="utf-8") if not line.startswith("#")), delimiter="\t"))
    if len(rows) != 90:
        raise SystemExit(f"expected 90 jobs, found {len(rows)}")
    frontend = DATA.parents[0] / "experiments" / "phase5_baselines" / "checkpoints" / "tinycfl_frontend"
    for name in ("imu_encoder_multiclass_dev_s42.pt", "video_encoder_multiclass_dev_s42.pt"):
        if not (frontend / name).exists():
            raise SystemExit(f"missing TinyCFL frontend {frontend / name}")
    for fold in range(5):
        proto = DATA / f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos" / "proposed"
        if not (proto / "train.pkl").exists() or not (proto / "test.pkl").exists():
            raise SystemExit(f"missing strict proposed data fold {fold}")
    model = FedAvgAttention(num_classes=11)
    imu = torch.randn(2, 140, 6)
    camera = torch.randn(2, 32, 1280)
    with torch.no_grad():
        out = model(imu, camera)
    if tuple(out.shape) != (2, 11):
        raise SystemExit(f"attention fusion shape {tuple(out.shape)}")
    restored = build_fusion_model("A4PLR", 11)
    if tuple(restored.gate_core.spectral_proj.weight.shape) != (128, 5):
        raise SystemExit("restored A4PLR is not Linear(5,128)")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    from tempfile import TemporaryDirectory
    from baselines.train_protocol_fedavg import run_protocol_fedavg
    with TemporaryDirectory() as tmp:
        smoke = run_protocol_fedavg(
            "fedmm_attn",
            DATA / "protocol_dev_v2_fallpos",
            task="multiclass",
            seed=42,
            rounds=1,
            batch_size=4,
            local_epochs=1,
            lr=0.0005,
            clients_per_round=2,
            eval_split="val",
            selection_metric="macro_f1",
            lr_schedule="cosine",
            warmup_rounds=5,
            output_dir=Path(tmp) / "runs",
            run_profile="phase16_smoke",
            quiet=True,
        )
        if smoke["result"].get("best_round") != 1:
            raise SystemExit(f"smoke best_round={smoke['result'].get('best_round')}")
    print("phase16 preflight ok")


if __name__ == "__main__":
    main()
