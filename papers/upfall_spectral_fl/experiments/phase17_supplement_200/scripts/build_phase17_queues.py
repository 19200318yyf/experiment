#!/usr/bin/env python3
"""Build Phase17 supplement queues (E1–E5, locked O2)."""
from __future__ import annotations

import argparse
from pathlib import Path

from common import HEADER, PHASE, SEEDS, o2_row, write_queue

E1_VARIANTS = (
    ("IMUL", "IMU-only"),
    ("VIDEOL", "Video-only"),
    ("A0L", "Feature-concat"),
)
E2_VARIANTS = (
    ("A4PLU", "MACSF-unnormalized"),
    ("A4PL", "MACSF-full-complex"),
)
E3_SETTINGS = (
    ("default", 4, None, "rectangular", True),
    ("segments1", 1, None, "rectangular", True),
    ("segments2", 2, None, "rectangular", True),
    ("segments8", 8, None, "rectangular", True),
    ("fft16", 4, 16, "rectangular", True),
    ("fft32", 4, 32, "rectangular", True),
    ("hann", 4, None, "hann", True),
    ("hamming", 4, None, "hamming", True),
    ("dropdc", 4, None, "rectangular", False),
)
E4_STRATEGIES = (
    ("fedprox", "FedProx", 0.01),
    ("scaffold", "SCAFFOLD", 0.0),
    ("fedper", "FedPer", 0.0),
)


def dev_rows(experiment: str, variant: str, paper: str, **extra) -> list[dict[str, str]]:
    return [
        o2_row(
            f"{experiment}_dev_{variant}_s{seed}",
            experiment,
            "A1",
            variant,
            paper,
            seed,
            **extra,
        )
        for seed in SEEDS
    ]


def strict_rows(experiment: str, variant: str, paper: str, **extra) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for fold in range(5):
        protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
        for seed in SEEDS:
            rows.append(
                o2_row(
                    f"{experiment}_strict_f{fold}_{variant}_s{seed}",
                    experiment,
                    "A2",
                    variant,
                    paper,
                    seed,
                    protocol=protocol,
                    eval_split="test",
                    fold=fold,
                    num_clients=12,
                    inner_val_trial=2,
                    **extra,
                )
            )
    return rows


def build_e1() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for variant, paper in E1_VARIANTS:
        rows.extend(dev_rows("E1", variant, paper))
    return rows


def build_e2() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for variant, paper in E2_VARIANTS:
        rows.extend(dev_rows("E2", variant, paper))
        rows.extend(strict_rows("E2", variant, paper))
    return rows


def build_e3() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for label, segments, fft, window, keep_dc in E3_SETTINGS:
        for seed in SEEDS:
            rows.append(
                o2_row(
                    f"E3_{label}_A4PLR_s{seed}",
                    "E3",
                    "A1",
                    "A4PLR",
                    "MACSF",
                    seed,
                    num_segments=segments,
                    fft_length=fft,
                    window=window,
                    keep_dc=keep_dc,
                )
            )
    return rows


def build_e4() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for fed_method, paper, mu in E4_STRATEGIES:
        for seed in SEEDS:
            rows.append(
                o2_row(
                    f"E4_{fed_method}_dev_A1L_s{seed}",
                    "E4",
                    "A1",
                    "A1L",
                    paper,
                    seed,
                    fed_method=fed_method,
                    fedprox_mu=mu,
                )
            )
        if fed_method == "fedper":
            continue
        for fold in range(5):
            protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
            for seed in SEEDS:
                rows.append(
                    o2_row(
                        f"E4_{fed_method}_strict_f{fold}_A1L_s{seed}",
                        "E4",
                        "A2",
                        "A1L",
                        paper,
                        seed,
                        protocol=protocol,
                        eval_split="test",
                        fold=fold,
                        num_clients=12,
                        inner_val_trial=2,
                        fed_method=fed_method,
                        fedprox_mu=mu,
                    )
                )
    return rows


def build_e5() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for seed in SEEDS:
        rows.append(
            o2_row(
                f"E5_dev_A4PLR_s{seed}",
                "E5",
                "A1",
                "A4PLR",
                "MACSF",
                seed,
                task="binary",
                selection_metric="accuracy",
            )
        )
    rows.extend(
        strict_rows(
            "E5",
            "A4PLR",
            "MACSF",
            task="binary",
            selection_metric="accuracy",
        )
    )
    for seed in SEEDS:
        rows.append(
            o2_row(
                f"E5_trial3_A4PLR_s{seed}",
                "E5",
                "A3",
                "A4PLR",
                "MACSF",
                seed,
                task="binary",
                protocol="protocol_final_v2_fallpos",
                eval_split="test",
                selection_metric="accuracy",
                require_disjoint=0,
                inner_val_trial=2,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PHASE / "jobs")
    args = parser.parse_args()
    groups = {
        "queue_e1_modality.txt": build_e1(),
        "queue_e2_normalization.txt": build_e2(),
        "queue_e3_sensitivity.txt": build_e3(),
        "queue_e4_federated.txt": build_e4(),
        "queue_e5_binary.txt": build_e5(),
    }
    for name, rows in groups.items():
        write_queue(args.output_dir / name, rows, name)
        print(f"{name}: {len(rows)} jobs")
    priority = build_e2() + build_e5() + build_e1() + build_e4() + build_e3()
    write_queue(args.output_dir / "queue_all.txt", priority, "Phase17 supplement ordered queue")
    print(f"queue_all.txt: {len(priority)} jobs (expected 220)")


if __name__ == "__main__":
    main()
