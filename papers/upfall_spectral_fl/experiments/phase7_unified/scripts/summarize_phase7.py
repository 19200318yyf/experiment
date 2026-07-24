"""汇总 Phase7 UPU 实验 runs（r50lin_v2fp · 50轮）。"""
from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

PHASE7 = Path(__file__).resolve().parents[1]
RUNS_DIR = PHASE7 / "runs"
SUMMARIES_DIR = PHASE7 / "summaries"
SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

TOOLS = PHASE7.parents[1] / "code" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))


def _parse_seed(name: str) -> int | None:
    m = re.search(r"_s(\d+)", name)
    return int(m.group(1)) if m else None


def _metric_from_result(data: dict) -> tuple[float | None, float | None]:
    """返回 (accuracy, macro_f1)。"""
    vm = (
        data.get("val_metrics")
        or data.get("val_metrics_modality_mean")
        or data.get("test_metrics")
        or data.get("val_metrics")
        or {}
    )
    if isinstance(vm, dict) and "accuracy" not in vm and "macro_f1" not in vm:
        # FL-FD binary 嵌套
        if "accuracy" in data:
            acc = float(data["accuracy"])
            return acc, data.get("macro_f1")
    acc = vm.get("accuracy")
    f1 = vm.get("macro_f1")
    if acc is None and data.get("best_val_acc_modality_mean") is not None:
        acc = data["best_val_acc_modality_mean"]
    if acc is None and data.get("best_val_acc") is not None:
        acc = data["best_val_acc"]
    return (float(acc) if acc is not None else None, float(f1) if f1 is not None else None)


def _load_run(run_dir: Path, base: Path) -> dict | None:
    rp = run_dir / "result.json"
    if not rp.exists():
        return None
    with open(rp, encoding="utf-8") as f:
        data = json.load(f)
    cfgp = run_dir / "run_config.json"
    cfg = {}
    if cfgp.exists():
        with open(cfgp, encoding="utf-8") as f:
            cfg = json.load(f)
    task = data.get("task") or cfg.get("task") or ("multiclass" if "multiclass" in run_dir.name else "binary")
    method = data.get("method") or cfg.get("method") or cfg.get("variant") or "unknown"
    if base.name == "flfd" or "phase7_unified" in run_dir.name:
        method = "flfd_ts_c1"
    elif "tinycfl" in run_dir.name:
        method = "tinycfl_full"
    elif "fedavg" in run_dir.name:
        method = "fedavg"
    elif method.lower().endswith("l") and len(method) <= 4:
        method = method.lower()
    elif "tinycfl" in run_dir.name:
        method = "tinycfl_full"
    acc, f1 = _metric_from_result(data)
    if acc is None and isinstance(data.get("val_metrics"), dict):
        acc, f1 = _metric_from_result({"val_metrics": data["val_metrics"], **data})
    if acc is None and data.get("val_metrics_modality_mean"):
        acc = data["val_metrics_modality_mean"].get("accuracy")
        f1 = data["val_metrics_modality_mean"].get("macro_f1")
    if acc is None and data.get("classification"):
        acc = data["classification"].get("accuracy")
        f1 = data["classification"].get("f1")
    return {
        "method": method,
        "task": task,
        "seed": _parse_seed(run_dir.name),
        "accuracy": acc,
        "macro_f1": f1,
        "run_dir": str(run_dir),
        "name": run_dir.name,
    }


def collect_runs() -> list[dict]:
    rows: list[dict] = []
    for base in [RUNS_DIR, RUNS_DIR / "flfd"]:
        if not base.exists():
            continue
        for run_dir in sorted(base.iterdir()):
            if not run_dir.is_dir():
                continue
            if "r50lin_v2fp" not in run_dir.name and base.name != "flfd":
                # phase7 主表 run 均带 profile 后缀；fedavg/tinycfl 亦同
                if not any(x in run_dir.name for x in ("participating_v2fp", "phase7_unified")):
                    continue
            row = _load_run(run_dir, base)
            if row and row.get("accuracy") is not None:
                rows.append(row)
    # 同 method×task×seed 保留最新目录名
    latest: dict[tuple, dict] = {}
    for r in rows:
        key = (r["method"], r["task"], r["seed"])
        if key not in latest or r["name"] > latest[key]["name"]:
            latest[key] = r
    return list(latest.values())


def aggregate(rows: list[dict]) -> dict:
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["method"], r["task"])].append(r)

    out = {}
    for (method, task), items in sorted(buckets.items()):
        accs = [x["accuracy"] for x in items if x["accuracy"] is not None]
        f1s = [x["macro_f1"] for x in items if x["macro_f1"] is not None]
        out[f"{method}|{task}"] = {
            "method": method,
            "task": task,
            "n_seeds": len(items),
            "accuracy_mean": st.mean(accs) if accs else None,
            "accuracy_std": st.stdev(accs) if len(accs) > 1 else 0.0,
            "macro_f1_mean": st.mean(f1s) if f1s else None,
            "macro_f1_std": st.stdev(f1s) if len(f1s) > 1 else 0.0,
            "per_seed": {str(x["seed"]): x for x in items},
        }
    return out


def main():
    rows = collect_runs()
    summary = aggregate(rows)
    out_path = SUMMARIES_DIR / "phase7_upu_summary.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"runs": rows, "aggregate": summary, "n_runs": len(rows)}, f, indent=2, ensure_ascii=False)
    print(f"已汇总 {len(rows)} 条 run -> {out_path}")
    for key, v in sorted(summary.items()):
        acc = v["accuracy_mean"]
        std = v["accuracy_std"]
        if acc is not None:
            print(f"  {v['method']:20s} {v['task']:10s} Acc={acc:.2f}±{std:.2f}% (n={v['n_seeds']})")


if __name__ == "__main__":
    main()
