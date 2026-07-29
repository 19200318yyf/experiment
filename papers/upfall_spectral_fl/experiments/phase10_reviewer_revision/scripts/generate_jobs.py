#!/usr/bin/env python3
"""Generate deterministic Phase 10 training queues."""
from __future__ import annotations

import argparse
from pathlib import Path


SEEDS = (42, 43, 44, 45, 46)
TASKS = ("binary", "multiclass")
HEADER = (
    "# method\tvariant\ttask\tseed\tprotocol_dir\teval_split\trun_profile\t"
    "num_segments\tfft_length\twindow\tkeep_dc"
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
    values = (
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
    )
    return "\t".join(values)


def write_queue(path: Path, rows: list[str]) -> None:
    if len(rows) != len(set(rows)):
        raise AssertionError(f"duplicate jobs in {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    print(f"{path.name}: {len(rows)} jobs")


def build_participating() -> list[str]:
    specifications = (
        ("centralized", "A4L"),
        ("local_only", "A4L"),
        ("fedavg", "A1L"),
        ("fedprox", "A1L"),
        ("scaffold", "A1L"),
        ("fedper", "A1L"),
        ("fedavg", "A4L"),
    )
    return [
        line(method, variant, task, seed, "protocol_dev_v2_fallpos", "val", "phase10_participating_v1")
        for method, variant in specifications
        for task in TASKS
        for seed in SEEDS
    ]


def build_strict() -> list[str]:
    specifications = (
        ("centralized", "A4L"),
        ("fedavg", "A1L"),
        ("fedprox", "A1L"),
        ("scaffold", "A1L"),
        ("fedavg", "A4L"),
    )
    rows = []
    for fold in range(5):
        protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
        profile = f"phase10_subject_heldout_strict_v1_f{fold}"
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
            f"phase10_sensitivity_{name}",
            num_segments,
            fft_length,
            window,
            keep_dc,
        )
        for name, num_segments, fft_length, window, keep_dc in configurations
        for seed in SEEDS
    ]


def build_personalization() -> list[str]:
    return [
        "\t".join(("fedper", "multiclass", str(seed), str(fold), "heldout_b1_head_only_v1"))
        for fold in range(5)
        for seed in SEEDS
    ]


def build_adapted_baselines() -> list[str]:
    return [
        "\t".join((method, task, str(seed)))
        for method in ("tinycfl_full", "flfd_ts_c1")
        for task in TASKS
        for seed in SEEDS
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "jobs")
    args = parser.parse_args()
    write_queue(args.output_dir / "01_participating.tsv", build_participating())
    write_queue(args.output_dir / "02_subject_heldout.tsv", build_strict())
    write_queue(args.output_dir / "03_spectral_sensitivity.tsv", build_sensitivity())
    personalization = build_personalization()
    personalization_path = args.output_dir / "04_personalization.tsv"
    personalization_path.write_text(
        "# method\ttask\tseed\tfold\trun_profile\n" + "\n".join(personalization) + "\n",
        encoding="utf-8",
    )
    print(f"{personalization_path.name}: {len(personalization)} jobs")
    adapted = build_adapted_baselines()
    adapted_path = args.output_dir / "05_adapted_baselines.tsv"
    adapted_path.write_text(
        "# method\ttask\tseed\n" + "\n".join(adapted) + "\n",
        encoding="utf-8",
    )
    print(f"{adapted_path.name}: {len(adapted)} jobs")


if __name__ == "__main__":
    main()
