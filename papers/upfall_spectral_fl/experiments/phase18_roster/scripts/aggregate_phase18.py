#!/usr/bin/env python3
"""Summarize Phase18 B1/B2 result.json into analysis JSON (safe to rerun)."""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]


def mean_std(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "std": None}
    if len(values) == 1:
        return {"n": 1, "mean": values[0], "std": 0.0}
    return {"n": len(values), "mean": statistics.mean(values), "std": statistics.stdev(values)}


def metric_pack(rows: list[dict], keys: tuple[str, ...]) -> dict:
    out = {}
    for key in keys:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        out[key] = mean_std(values)
    return out


def main() -> None:
    groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for done_path in sorted((PHASE / "runs").glob("*/DONE.json")):
        payload = json.loads(done_path.read_text(encoding="utf-8"))
        if payload.get("status") != "DONE":
            continue
        result = json.loads((done_path.parent / "result.json").read_text(encoding="utf-8"))
        config = payload.get("config") or {}
        metrics = result.get("test_metrics") or result.get("val_metrics") or {}
        key = (str(config.get("method_paper") or payload.get("method")), str(config.get("task")), str(payload.get("stage")))
        groups[key].append({
            "job_id": payload.get("job_id"),
            "fold": payload.get("fold"),
            "seed": payload.get("seed"),
            "best_round": result.get("best_round"),
            **{name: metrics.get(name) for name in (
                "macro_f1", "accuracy", "fall_f1", "fall_recall", "specificity",
                "ppv", "npv", "balanced_accuracy", "mcc", "auroc", "auprc",
            )},
        })
    summary = {}
    for (method, task, stage), rows in sorted(groups.items()):
        summary.setdefault(method, {}).setdefault(task, {})[stage] = {
            "n": len(rows),
            "metrics": metric_pack(rows, (
                "macro_f1", "accuracy", "fall_f1", "fall_recall", "specificity",
            )),
            "best_round": mean_std([float(row["best_round"]) for row in rows if row.get("best_round") is not None]),
            "runs": rows,
        }
    out = PHASE / "analysis" / "phase18_aggregate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    for method, tasks in summary.items():
        for task, stages in tasks.items():
            for stage, payload in stages.items():
                f1 = payload["metrics"].get("macro_f1") or {}
                acc = payload["metrics"].get("accuracy") or {}
                print(f"{method:24s} {task:11s} {stage:3s} n={payload['n']:2d}  "
                      f"F1={f1.get('mean')} Acc={acc.get('mean')}")


if __name__ == "__main__":
    main()
