#!/usr/bin/env python3
"""Generate the independent Adam-aligned Phase 10 rerun queues."""
from __future__ import annotations

import argparse
from pathlib import Path


SEEDS = (42, 43, 44, 45, 46)
TASKS = ("binary", "multiclass")
OPTIMIZER = "adam"
LEARNING_RATE = 0.001
HEADER = (
    "# method\tvariant\ttask\tseed\tprotocol_dir\teval_split\trun_profile\t"
    "num_segments\tfft_length\twindow\tkeep_dc\toptimizer\tlearning_rate"
)


def line(
    method: str,
    variant: str,
    task: str,
    seed: int,
    protocol_dir: str,
    eval_split: str,
    run_profile: str,
    num_segments: int = 4,
    fft_length: int | None = None,
    window: str = "rectangular",
    keep_dc: bool = True,
) -> str:
    return "\t".join((
        method,
        variant,
        task,
        str(seed),
        protocol_dir,
        eval_split,
        run_profile,
        str(num_segments),
        "-" if fft_length is None else str(fft_length),
        window,
        "1" if keep_dc else "0",
        OPTIMIZER,
        str(LEARNING_RATE),
    ))


def write_queue(path: Path, rows: list[str]) -> None:
    if len(rows) != len(set(rows)):
        raise AssertionError(f"duplicate jobs in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"{path.name}: {len(rows)} jobs")


def build_participating() -> list[str]:
    # SCAFFOLD is deliberately excluded: its implementation requires SGD and
    # its existing five-seed Phase 10 result is reused during final aggregation.
    specifications = (
        ("centralized", "A4L"),
        ("local_only", "A4L"),
        ("fedavg", "A1L"),
        ("fedprox", "A1L"),
        ("fedper", "A1L"),
        ("fedavg", "A4L"),
    )
    return [
        line(
            method,
            variant,
            task,
            seed,
            "protocol_dev_v2_fallpos",
            "val",
            "phase10_adam_aligned_participating_v1",
        )
        for method, variant in specifications
        for task in TASKS
        for seed in SEEDS
    ]


def build_strict() -> list[str]:
    # Local-only and FedPer have no zero-shot global-model definition here.
    # SCAFFOLD remains on its method-required SGD protocol and is reused.
    specifications = (
        ("centralized", "A4L"),
        ("fedavg", "A1L"),
        ("fedprox", "A1L"),
        ("fedavg", "A4L"),
    )
    rows: list[str] = []
    for fold in range(5):
        protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
        profile = f"phase10_adam_aligned_subject_heldout_strict_v1_f{fold}"
        for method, variant in specifications:
            for task in TASKS:
                for seed in SEEDS:
                    rows.append(line(method, variant, task, seed, protocol, "test", profile))
    return rows


def build_sensitivity() -> list[str]:
    configurations = (
        ("segments1", 1, None, "rectangular", True),
        ("segments2", 2, None, "rectangular", True),
        ("segments8", 8, None, "rectangular", True),
        ("fft16", 4, 16, "rectangular", True),
        ("fft32", 4, 32, "rectangular", True),
        ("hann", 4, None, "hann", True),
        ("hamming", 4, None, "hamming", True),
        ("dropdc", 4, None, "rectangular", False),
    )
    return [
        line(
            "fedavg",
            "A4L",
            "multiclass",
            seed,
            "protocol_dev_v2_fallpos",
            "val",
            f"phase10_adam_aligned_sensitivity_{name}_v1",
            num_segments,
            fft_length,
            window,
            keep_dc,
        )
        for name, num_segments, fft_length, window, keep_dc in configurations
        for seed in SEEDS
    ]


def build_flfd_metrics() -> list[str]:
    return ["\t".join((task, str(seed))) for task in TASKS for seed in SEEDS]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "jobs_adam_aligned",
    )
    args = parser.parse_args()
    write_queue(args.output_dir / "01_participating.tsv", build_participating())
    write_queue(args.output_dir / "02_subject_heldout.tsv", build_strict())
    write_queue(args.output_dir / "03_spectral_sensitivity.tsv", build_sensitivity())
    flfd_rows = build_flfd_metrics()
    flfd_path = args.output_dir / "04_flfd_metrics.tsv"
    flfd_path.write_text(
        "# task\tseed\n" + "\n".join(flfd_rows) + "\n",
        encoding="utf-8",
    )
    print(f"{flfd_path.name}: {len(flfd_rows)} jobs")


if __name__ == "__main__":
    main()
