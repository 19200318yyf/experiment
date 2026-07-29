#!/usr/bin/env python3
"""Build deterministic five-fold strict subject-held-out manifests."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
WORKSPACE = PHASE.parents[1]
CODE = WORKSPACE / "code"
for path in (CODE, CODE / "tools"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from revision.subject_protocol import build_strict_fold, load_jsonl, unique_events, validate_subject_disjoint, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-dir", type=Path, default=WORKSPACE / "manifest")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "manifest")
    args = parser.parse_args()

    dev = load_jsonl(args.manifest_dir / "events_dev_v2_fallpos.jsonl")
    final = load_jsonl(args.manifest_dir / "events_final_v2_fallpos.jsonl")
    events = unique_events(dev, final)
    fold_spec = json.loads((args.manifest_dir / "subject_folds_v1.json").read_text(encoding="utf-8"))

    summaries = {}
    for fold_index in range(int(fold_spec["n_folds"])):
        spec = fold_spec["folds"][f"fold_{fold_index}"]
        rows = build_strict_fold(events, set(spec["train"]), set(spec["test"]))
        for row in rows:
            row["eval_protocol"] = "subject_heldout_strict_v1"
            row["outer_fold"] = fold_index
        summary = validate_subject_disjoint(rows)
        summary.update({
            "n_events": len(rows),
            "n_train_events": sum(row["split"] == "train" for row in rows),
            "n_test_events": sum(row["split"] == "test" for row in rows),
        })
        output = args.output_dir / f"events_subject_heldout_strict_fold{fold_index}_v1.jsonl"
        write_jsonl(output, rows)
        summaries[f"fold_{fold_index}"] = summary
        print(f"fold={fold_index} train_subjects=12 test_subjects=3 events={len(rows)} -> {output}")

    summary_path = args.output_dir / "subject_heldout_strict_v1_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"summary -> {summary_path}")


if __name__ == "__main__":
    main()

