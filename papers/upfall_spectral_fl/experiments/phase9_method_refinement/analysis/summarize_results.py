"""Collect historical and Phase 9 evidence without mixing dev and final splits."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

PHASE = Path(__file__).resolve().parents[1]
EXPERIMENTS = PHASE.parent
CORRECTED = EXPERIMENTS / "corrected_cross_spectrum"
PHASE7 = EXPERIMENTS / "phase7_unified"

METHOD_NAMES = {
    "a1l": "时域门控融合",
    "a4pl": "普通直接频域注入",
    "a4ln": "归一化直接频域注入",
    "a4l": "受控频域残差",
    "a4plu": "未归一化复交叉频谱",
    "a4plr": "归一化交叉频谱（仅实部）",
    "imul": "仅惯性模态",
    "videol": "仅视觉模态",
}
DEV_REQUIRED = ("a4ln", "a4plu", "a4plr", "imul", "videol")
FINAL_CANDIDATES = ("a4pl", "a4ln", "a4plu", "a4plr")


def _record(
    *, method: str, task: str, seed: int, split: str, accuracy: float,
    macro_f1: float, confusion_matrix: Any = None, round_history: Any = None,
    comm_summary: Any = None, source: str, priority: int,
) -> dict[str, Any]:
    return {
        "method": method.lower(),
        "method_name": METHOD_NAMES.get(method.lower(), method),
        "task": task,
        "seed": int(seed),
        "split": split,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "confusion_matrix": confusion_matrix,
        "round_history": round_history or [],
        "comm_summary": comm_summary or {},
        "source": source,
        "priority": priority,
    }


def _load_raw_runs(
    root: Path, priority: int, allowed_profiles: set[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for result_path in sorted((root / "runs").glob("*/result.json")):
        config_path = result_path.with_name("run_config.json")
        if not config_path.is_file():
            continue
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        method = str(config.get("method") or result.get("method") or "").lower()
        if (
            method not in METHOD_NAMES
            or config.get("task") != "multiclass"
            or config.get("run_profile") not in allowed_profiles
        ):
            continue
        metrics = result.get("test_metrics")
        split = "final" if isinstance(metrics, dict) else "dev"
        if not isinstance(metrics, dict):
            metrics = result.get("val_metrics")
        if not isinstance(metrics, dict) or "accuracy" not in metrics:
            continue
        rows.append(_record(
            method=method,
            task="multiclass",
            seed=int(config.get("seed", -1)),
            split=split,
            accuracy=metrics["accuracy"],
            macro_f1=metrics.get("macro_f1", metrics["accuracy"]),
            confusion_matrix=metrics.get("confusion_matrix"),
            round_history=result.get("round_history"),
            comm_summary=result.get("comm_summary"),
            source=str(result_path),
            priority=priority,
        ))
    return rows


def _load_corrected_extract() -> list[dict[str, Any]]:
    path = CORRECTED / "analysis" / "extract.json"
    if not path.is_file():
        return []
    rows = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        method = str(item.get("method", "")).lower()
        if method not in METHOD_NAMES or item.get("task") != "multiclass":
            continue
        split = "final" if item.get("split") == "test" else "dev"
        rows.append(_record(
            method=method, task="multiclass", seed=item["seed"], split=split,
            accuracy=item["acc"], macro_f1=item["f1"],
            confusion_matrix=item.get("cm"), source=str(path), priority=20,
        ))
    return rows


def _load_phase7_summary() -> list[dict[str, Any]]:
    path = PHASE7 / "summaries" / "phase7_upu_summary.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for item in data.get("runs", []):
        method = str(item.get("method", "")).lower()
        if method not in METHOD_NAMES or item.get("task") != "multiclass":
            continue
        rows.append(_record(
            method=method, task="multiclass", seed=item["seed"], split="dev",
            accuracy=item["accuracy"], macro_f1=item["macro_f1"],
            source=str(path), priority=10,
        ))
    return rows


def collect_records() -> list[dict[str, Any]]:
    candidates = [
        *_load_phase7_summary(),
        *_load_corrected_extract(),
        *_load_raw_runs(PHASE7, 15, {"r50lin_v2fp"}),
        *_load_raw_runs(CORRECTED, 25, {
            "r50lin_qcvnorm_v2fp", "r50lin_qcvnorm_finalv2",
        }),
        *_load_raw_runs(PHASE, 30, {
            "r50lin_refine_v2fp", "r50lin_refine_finalv2",
        }),
    ]
    chosen: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in candidates:
        key = (row["method"], row["split"], row["seed"])
        old = chosen.get(key)
        if old is None or row["priority"] > old["priority"]:
            chosen[key] = row
    return sorted(chosen.values(), key=lambda r: (r["split"], r["method"], r["seed"]))


def aggregate(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        groups[(row["method"], row["split"])].append(row)
    output = []
    for (method, split), rows in sorted(groups.items()):
        acc = [r["accuracy"] for r in rows]
        f1 = [r["macro_f1"] for r in rows]
        comm_total = [
            float(r["comm_summary"]["cumulative_total_bytes"]) / (1024 ** 2)
            for r in rows
            if "cumulative_total_bytes" in r.get("comm_summary", {})
        ]
        row = {
            "method": method,
            "method_name": METHOD_NAMES.get(method, method),
            "split": split,
            "n_seeds": len(rows),
            "seeds": [r["seed"] for r in rows],
            "accuracy_mean": statistics.mean(acc),
            "accuracy_std": statistics.stdev(acc) if len(acc) > 1 else 0.0,
            "macro_f1_mean": statistics.mean(f1),
            "macro_f1_std": statistics.stdev(f1) if len(f1) > 1 else 0.0,
        }
        if comm_total:
            row["communication_total_mib_mean"] = statistics.mean(comm_total)
            row["communication_per_round_mib_mean"] = statistics.mean(comm_total) / 50.0
        output.append(row)
    return output


def select_final_method(summary: list[dict[str, Any]]) -> dict[str, Any]:
    by_method = {
        row["method"]: row for row in summary
        if row["split"] == "dev" and row["method"] in FINAL_CANDIDATES
    }
    missing = [m for m in FINAL_CANDIDATES if by_method.get(m, {}).get("n_seeds") != 3]
    if missing:
        raise RuntimeError(f"最终候选的开发结果不完整: {', '.join(missing)}")
    best_mean = max(by_method[m]["accuracy_mean"] for m in FINAL_CANDIDATES)
    near_best = [
        by_method[m] for m in FINAL_CANDIDATES
        if best_mean - by_method[m]["accuracy_mean"] <= 0.3
    ]
    selected = min(
        near_best,
        key=lambda r: (r["accuracy_std"], -r["accuracy_mean"], -r["macro_f1_mean"]),
    )
    return {
        "method": selected["method"],
        "method_name": selected["method_name"],
        "rule": "平均Accuracy距最高值不超过0.3个百分点时，优先标准差更低者；再比较平均Accuracy和Macro-F1",
        "best_accuracy_mean": best_mean,
        "selected_metrics": selected,
        "eligible_candidates": near_best,
    }


def write_outputs(records: list[dict[str, Any]], summary: list[dict[str, Any]], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    serializable = [{k: v for k, v in r.items() if k != "priority"} for r in records]
    (output / "records.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = [
            "method", "method_name", "split", "n_seeds", "seeds",
            "accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std",
            "communication_total_mib_mean", "communication_per_round_mib_mean",
        ]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summary:
            writer.writerow({
                **row,
                "seeds": "/".join(map(str, row["seeds"])),
                "communication_total_mib_mean": row.get("communication_total_mib_mean", ""),
                "communication_per_round_mib_mean": row.get("communication_per_round_mib_mean", ""),
            })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=PHASE / "generated")
    parser.add_argument("--prepare-final-queue", type=Path, default=None)
    args = parser.parse_args()

    records = collect_records()
    summary = aggregate(records)
    write_outputs(records, summary, args.output_dir)

    dev_counts = {
        method: sum(r["split"] == "dev" and r["method"] == method for r in records)
        for method in DEV_REQUIRED
    }
    incomplete = {k: v for k, v in dev_counts.items() if v != 3}
    if incomplete:
        raise RuntimeError(f"Phase 9 开发实验不完整: {incomplete}")

    selection = select_final_method(summary)
    (args.output_dir / "selected_method.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    if args.prepare_final_queue is not None:
        args.prepare_final_queue.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# 由开发集结果自动生成；final v2 不参与方法选择",
            *[
                f"{selection['method']} multiclass {seed} final_v2 r50lin_refine_finalv2"
                for seed in (42, 43, 44)
            ],
        ]
        args.prepare_final_queue.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(selection, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
