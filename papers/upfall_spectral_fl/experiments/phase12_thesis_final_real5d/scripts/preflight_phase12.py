#!/usr/bin/env python3
"""Phase12 graph and data checks. Training is not started here."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
DATA = REPO / "papers" / "upfall_spectral_fl" / "data"
for path in (CODE, CODE / "tools", CODE / "proposed"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fusion_models import build_fusion_model, build_motion_cross_descriptor  # noqa: E402
import torch  # noqa: E402

EXPECTED = {
    "queue_all.txt": 105,
    "queue_shard0.txt": 53,
    "queue_shard1.txt": 52,
}


def check_queues() -> None:
    jobs = PHASE / "jobs"
    for name, n in EXPECTED.items():
        path = jobs / name
        rows = list(csv.DictReader((line for line in path.open(encoding="utf-8") if not line.startswith("#")), delimiter="\t"))
        if len(rows) != n:
            raise AssertionError(f"{name}: expected {n} jobs, found {len(rows)}")
        print(f"queue ok: {name} ({len(rows)})")
    all_rows = list(csv.DictReader((line for line in (jobs / "queue_all.txt").open(encoding="utf-8") if not line.startswith("#")), delimiter="\t"))
    ids = [row["job_id"] for row in all_rows]
    if len(ids) != len(set(ids)):
        raise AssertionError("duplicate job ids")
    a4plr = [row for row in all_rows if row["method_internal"] == "A4PLR"]
    if len(a4plr) != 70:
        raise AssertionError(f"expected 70 A4PLR jobs, found {len(a4plr)}")


def check_model() -> None:
    imu = torch.randn(2, 140, 6)
    camera = torch.randn(2, 32, 1280)
    real = build_motion_cross_descriptor(imu, camera, descriptor_mode="normalized_real")
    complex_desc = build_motion_cross_descriptor(imu, camera, descriptor_mode="normalized_complex")
    assert tuple(real.shape) == (2, 4, 5), real.shape
    assert tuple(complex_desc.shape) == (2, 4, 10), complex_desc.shape
    for classes in (2, 11):
        model = build_fusion_model("A4PLR", classes)
        assert model.spectral_descriptor_dim == 5
        assert model.gate_core.spectral_proj.in_features == 5
        assert model.residual_mode == "plain"
        with torch.no_grad():
            output = model(imu, camera)
        assert tuple(output.shape) == (2, classes)
        for variant in ("A4PL", "A4PLU"):
            other = build_fusion_model(variant, classes)
            assert other.spectral_descriptor_dim == 10
    print("model graph ok: A4PLR [B,4,5] Linear(5,128); A4PL/A4PLU remain 10-d")


def check_data() -> None:
    needed = ["protocol_dev_v2_fallpos", "protocol_final_v2_fallpos"] + [
        f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos" for fold in range(5)
    ]
    for name in needed:
        train = DATA / name / "proposed" / "train.pkl"
        if not train.exists():
            raise FileNotFoundError(train)
        split = "val.pkl" if name.endswith("dev_v2_fallpos") else "test.pkl"
        eval_path = DATA / name / "proposed" / split
        if not eval_path.exists():
            raise FileNotFoundError(eval_path)
    print("data ok")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-data", action="store_true")
    args = parser.parse_args()
    check_queues()
    check_model()
    if args.require_data:
        check_data()
    print("Phase12 preflight ok")


if __name__ == "__main__":
    main()
