#!/usr/bin/env python3
"""Combine Adam-aligned reruns with only the method-required legacy results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aggregate_results import METRICS, collect, summarize, write_csv


PHASE = Path(__file__).resolve().parents[1]
EXPECTED = {
    "participating": 70,
    "strict_heldout": 250,
    "spectral_sensitivity": 40,
    "personalization": 25,
    "adapted_baselines": 20,
}


def is_aligned(record: dict) -> bool:
    return str(record.get("run_profile", "")).startswith("phase10_adam_aligned_")


def is_reused_legacy(record: dict) -> bool:
    if record["experiment"] in ("participating", "strict_heldout"):
        return record["method"] == "scaffold" and record.get("optimizer") == "sgd"
    if record["experiment"] == "adapted_baselines":
        return record["method"] == "tinycfl_adapted"
    return record["experiment"] == "personalization"


def validate_aligned(records: list[dict]) -> None:
    for record in records:
        if record.get("optimizer") != "adam" or float(record.get("learning_rate", -1.0)) != 0.001:
            raise RuntimeError(
                "non-aligned result found in Adam suite: "
                f"{record['run_dir']} optimizer={record.get('optimizer')} "
                f"learning_rate={record.get('learning_rate')}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned-runs", type=Path, default=PHASE / "runs_adam_aligned")
    parser.add_argument("--legacy-runs", type=Path, default=PHASE / "runs")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PHASE / "generated_adam_aligned" / "summaries",
    )
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    aligned_collected = collect(args.aligned_runs)
    aligned_unified = [record for record in aligned_collected if is_aligned(record)]
    validate_aligned(aligned_unified)
    aligned_flfd = [
        record for record in aligned_collected
        if record["experiment"] == "adapted_baselines" and record["method"] == "flfd_adapted"
    ]
    aligned = aligned_unified + aligned_flfd
    reused = [record for record in collect(args.legacy_runs) if is_reused_legacy(record)]
    records = aligned + reused

    identities = [
        (row["experiment"], row["method"], row["variant"], row["task"], row["fold"], row["seed"])
        for row in records
    ]
    if len(identities) != len(set(identities)):
        raise RuntimeError("duplicate result identities after Adam/legacy merge")

    counts = {name: sum(row["experiment"] == name for row in records) for name in EXPECTED}
    if args.require_complete and counts != EXPECTED:
        raise RuntimeError(f"incomplete Adam-aligned results: counts={counts}, expected={EXPECTED}")

    records.sort(key=lambda row: (
        row["experiment"], row["method"], row["variant"], row["task"],
        -1 if row["fold"] is None else row["fold"], row["seed"],
    ))
    summaries = summarize(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "counts": counts,
        "expected": EXPECTED,
        "protocols": {
            "adam_aligned": "Adam, learning rate 0.001; all non-SCAFFOLD unified comparisons",
            "scaffold_reused": "SGD, learning rate 0.01; required by the current SCAFFOLD implementation",
            "personalization_reused": "existing held-out head-only FedPer evaluation",
            "tinycfl_reused": "existing method-specific TinyCFL-adapted runs",
            "flfd_rerun": "fresh FL-FD-adapted runs with complete classification metrics",
        },
        "groups": summaries,
    }
    (args.output_dir / "raw_results.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if records:
        write_csv(args.output_dir / "raw_results.csv", records)
        write_csv(args.output_dir / "summary.csv", summaries)
    print(f"aggregated {len(records)} effective runs: {counts}")


if __name__ == "__main__":
    main()
