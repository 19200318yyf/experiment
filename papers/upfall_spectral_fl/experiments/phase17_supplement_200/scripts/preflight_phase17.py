#!/usr/bin/env python3
"""Fail-fast checks before Phase17 supplement runs."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from common import DATA, PHASE, setup_import_paths

setup_import_paths()
from fusion_models import build_fusion_model  # noqa: E402
from revision.unified_runner import RunnerConfig, run_unified_experiment  # noqa: E402
import torch  # noqa: E402


def main() -> None:
    queue = PHASE / "jobs" / "queue_all.txt"
    if not queue.exists():
        raise SystemExit("run build_phase17_queues.py first")
    rows = list(csv.DictReader((line for line in queue.open(encoding="utf-8") if not line.startswith("#")), delimiter="\t"))
    if len(rows) != 220:
        raise SystemExit(f"expected 220 jobs, found {len(rows)}")
    for variant in ("IMUL", "VIDEOL", "A0L", "A4PLU", "A4PL", "A4PLR", "A1L"):
        build_fusion_model(variant, 11)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")
    proto = DATA / "protocol_dev_v2_fallpos"
    if not (proto / "proposed" / "train.pkl").exists():
        raise SystemExit(f"missing {proto / 'proposed' / 'train.pkl'}")
    with TemporaryDirectory() as tmp:
        cfg = RunnerConfig(
            method="fedavg",
            task="multiclass",
            variant="A4PLU",
            protocol_dir=str(proto),
            eval_split="val",
            seed=42,
            rounds=1,
            batch_size=4,
            local_epochs=1,
            learning_rate=0.0005,
            clients_per_round=2,
            optimizer="adam",
            fedprox_mu=0.0,
            run_profile="phase17_smoke",
            spectral_num_segments=4,
            spectral_fft_length=None,
            spectral_window="rectangular",
            spectral_keep_dc=True,
            selection_metric="macro_f1",
            require_disjoint_clients=True,
            lr_schedule="cosine",
            warmup_rounds=5,
            min_learning_rate=1e-5,
            weight_decay=0.0,
            spectral_zero_init=False,
            spectral_alpha_warmup_rounds=0,
            spectral_learnable_alpha=False,
            spectral_alpha_init=0.1,
            spectral_lr_mult=1.0,
            inner_val_trial=None,
        )
        run_unified_experiment(cfg, Path(tmp), quiet=True)
    print("phase17 preflight ok")


if __name__ == "__main__":
    main()
