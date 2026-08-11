#!/usr/bin/env python3
"""Aggregate only completed Phase11 result.json files; never fill missing data."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]


def metric(result: dict, task: str) -> float | None:
    block = result.get("val_metrics") or result.get("test_metrics") or result.get("val_metrics")
    if not block:
        return None
    key = "macro_f1" if task == "multiclass" else "accuracy"
    value = block.get(key)
    return None if value is None else float(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-results", action="store_true")
    args = parser.parse_args()
    records: list[dict] = []
    for path in sorted((PHASE / "runs").glob("*/result.json")):
        run_dir = path.parent
        done = run_dir / "DONE.json"
        if not done.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        task = str(config["task"])
        records.append({
            "job_id": json.loads(done.read_text(encoding="utf-8")).get("job_id", run_dir.name),
            "stage": json.loads(done.read_text(encoding="utf-8")).get("stage", ""),
            "variant": config.get("variant"),
            "task": task,
            "seed": config.get("seed"),
            "fold": json.loads(done.read_text(encoding="utf-8")).get("fold", -1),
            "protocol": config.get("run_profile"),
            "metric": metric(payload, task),
            "run_dir": str(run_dir),
        })
    if args.require_results and not records:
        raise SystemExit("no completed Phase11 results; refusing to create placeholder numbers")
    out = PHASE / "summaries"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run_level.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys() if records else ["job_id", "stage", "variant", "task", "seed", "fold", "protocol", "metric", "run_dir"])
        writer.writeheader(); writer.writerows(records)
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for record in records:
        if record["metric"] is not None:
            grouped[(record["stage"], record["variant"], record["task"])].append(float(record["metric"]))
    summary_rows = []
    for (stage, variant, task), values in sorted(grouped.items()):
        summary_rows.append({
            "stage": stage, "variant": variant, "task": task, "n": len(values),
            "mean": statistics.mean(values),
            "std_ddof1": statistics.stdev(values) if len(values) > 1 else 0.0,
        })
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "variant", "task", "n", "mean", "std_ddof1"])
        writer.writeheader(); writer.writerows(summary_rows)
    (out / "result_source_ledger.md").write_text(
        "# Phase11 result source ledger\n\n"
        "本文件由 `summarize_phase11.py` 根据已完成运行目录生成。缺失运行不会被填充；均值使用样本标准差（ddof=1）。\n\n"
        + "\n".join(f"- `{r['job_id']}`: `{r['run_dir']}`" for r in records) + "\n",
        encoding="utf-8",
    )
    print(f"summarized {len(records)} completed runs into {out}")


if __name__ == "__main__":
    main()
