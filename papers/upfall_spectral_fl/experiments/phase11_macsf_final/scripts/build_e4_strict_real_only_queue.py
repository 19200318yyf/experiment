#!/usr/bin/env python3
"""Generate the 25-job real-only strict held-out ablation queue. Not part of recommended."""
from __future__ import annotations

from pathlib import Path

from build_phase11_queues import SEEDS, row, write_queue

PHASE = Path(__file__).resolve().parents[1]


def main() -> None:
    jobs = []
    for fold in range(5):
        protocol = f"protocol_subject_heldout_strict_fold{fold}_v1_fallpos"
        for seed in SEEDS:
            jobs.append(row(
                f"E4S_f{fold}_multiclass_s{seed}",
                "E4S",
                "multiclass",
                protocol,
                "test",
                seed,
                fold=fold,
                variant="A4PLR",
                checkpoint_rule="round50",
            ))
    path = PHASE / "jobs" / "queue_e4_real_only_strict.txt"
    write_queue(path, jobs)
    print(f"{path.name}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
