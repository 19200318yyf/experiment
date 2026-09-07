#!/usr/bin/env python3
"""Build batch-8 queues: cosine 1-d, centralized upper bound, unimodal P2."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import PHASE, SEEDS, o2_row, write_queue

P2_PROTO = "protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
P3_PROTO = "protocol_final_v2_fallpos"


def p1_rows(experiment: str, variant: str, paper: str, **extra) -> list[dict[str, str]]:
    return [
        o2_row(
            f"{experiment}_P1_{variant}_s{seed}",
            experiment,
            "P1",
            variant,
            paper,
            seed,
            **extra,
        )
        for seed in SEEDS
    ]


def p2_rows(experiment: str, variant: str, paper: str, **extra) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for fold in range(5):
        for seed in SEEDS:
            rows.append(
                o2_row(
                    f"{experiment}_P2_f{fold}_{variant}_s{seed}",
                    experiment,
                    "P2",
                    variant,
                    paper,
                    seed,
                    protocol=P2_PROTO.format(fold=fold),
                    eval_split="test",
                    fold=fold,
                    num_clients=12,
                    inner_val_trial=2,
                    **extra,
                )
            )
    return rows


def p3_rows(experiment: str, variant: str, paper: str, **extra) -> list[dict[str, str]]:
    return [
        o2_row(
            f"{experiment}_P3_{variant}_s{seed}",
            experiment,
            "P3",
            variant,
            paper,
            seed,
            protocol=P3_PROTO,
            eval_split="test",
            require_disjoint=0,
            inner_val_trial=2,
            **extra,
        )
        for seed in SEEDS
    ]


def three_protocol(experiment: str, variant: str, paper: str, **extra) -> list[dict[str, str]]:
    return p1_rows(experiment, variant, paper, **extra) + p2_rows(experiment, variant, paper, **extra) + p3_rows(
        experiment, variant, paper, **extra
    )


def build_cosine() -> list[dict[str, str]]:
    return three_protocol("B8_1", "A4COS", "cosine1d")


def build_central() -> list[dict[str, str]]:
    extra = dict(fed_method="centralized", rounds=100, local_epochs=1)
    rows: list[dict[str, str]] = []
    for variant, paper in (("A4PLR", "MACSF-central"), ("A1L", "gating-central")):
        rows.extend(three_protocol("B8_2", variant, paper, **extra))
    return rows


def build_unimodal_p2() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for variant, paper in (("IMUL", "IMU-only"), ("VIDEOL", "Video-only")):
        rows.extend(p2_rows("B8_3", variant, paper))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PHASE / "jobs")
    args = parser.parse_args()
    cosine = build_cosine()
    central = build_central()
    unimodal = build_unimodal_p2()
    groups = {
        "queue_B8_cosine1d.txt": cosine,
        "queue_B8_central.txt": central,
        "queue_B8_unimodal_p2.txt": unimodal,
        "queue_B8_tier1.txt": cosine + central + unimodal,
    }
    for name, rows in groups.items():
        write_queue(args.output_dir / name, rows, name)
        print(f"{name}: {len(rows)} jobs")
    expected = {"queue_B8_cosine1d.txt": 35, "queue_B8_central.txt": 70, "queue_B8_unimodal_p2.txt": 50, "queue_B8_tier1.txt": 155}
    for name, n in expected.items():
        got = len(groups[name])
        if got != n:
            raise SystemExit(f"{name}: expected {n} jobs, got {got}")


if __name__ == "__main__":
    main()
