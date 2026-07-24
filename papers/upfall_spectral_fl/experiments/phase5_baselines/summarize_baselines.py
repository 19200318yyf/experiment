"""跨方法汇总 phase5 runs（seed 内折均 → 跨 seed mean±std）。"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "code" / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from paths import PHASE5_RUNS_DIR, PHASE5_SUMMARIES_DIR


def _parse_run_name(name: str) -> dict:
    m = re.search(r"_s(\d+)", name)
    seed = int(m.group(1)) if m else None
    fold_m = re.search(r"_f(\d+)", name)
    fold = int(fold_m.group(1)) if fold_m else None
    proto = "participating"
    if "heldout_b0" in name:
        proto = "heldout_b0"
    elif "heldout_b1" in name:
        proto = "heldout_b1"
    return {"seed": seed, "fold": fold, "eval_protocol": proto}


def load_runs(runs_dir: Path, min_rounds: int = 5) -> list[dict]:
    """加载 run；同 method×protocol×task×seed 仅保留最新一条。"""
    raw: list[tuple[str, dict]] = []
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        rp = run_dir / "result.json"
        cfgp = run_dir / "run_config.json"
        if not rp.exists():
            continue
        if cfgp.exists():
            with open(cfgp, encoding="utf-8") as f:
                cfg = json.load(f)
            if int(cfg.get("rounds", min_rounds)) < min_rounds:
                continue
        with open(rp, encoding="utf-8") as f:
            data = json.load(f)
        data["_run_dir"] = str(run_dir)
        data["_parsed"] = _parse_run_name(run_dir.name)
        raw.append((run_dir.name, data))

    latest: dict[tuple, tuple[str, dict]] = {}
    for name, data in raw:
        p = data["_parsed"]
        key = (
            data.get("method", "unknown"),
            data.get("eval_protocol") or p["eval_protocol"],
            data.get("task", "binary"),
            p["seed"],
            p["fold"],
        )
        if key not in latest or name > latest[key][0]:
            latest[key] = (name, data)
    return [d for _, d in latest.values()]


def _metric_of(r: dict) -> float | None:
    vm = r.get("test_metrics") or r.get("val_metrics") or {}
    task = r.get("task") or r.get("label_schema", "")
    if r.get("task") == "multiclass" or r.get("label_schema") == "activity_11":
        return vm.get("macro_f1") or vm.get("accuracy")
    return vm.get("accuracy") or vm.get("macro_f1")


def summarize_layered(runs: list[dict]) -> dict:
    """按 method × eval_protocol 分层：fold 内先均，再跨 seed。"""
    buckets: dict[tuple, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in runs:
        method = r.get("method", "unknown")
        proto = r.get("eval_protocol") or r["_parsed"]["eval_protocol"]
        task = r.get("task", "binary")
        seed = r["_parsed"]["seed"]
        fold = r["_parsed"]["fold"]
        acc = _metric_of(r)
        if acc is None or seed is None:
            continue
        key = (method, proto, task)
        buckets[key][seed].append(float(acc))

    summary = {}
    for (method, proto, task), seed_scores in buckets.items():
        per_seed = {str(s): st.mean(v) for s, v in seed_scores.items() if v}
        vals = list(per_seed.values())
        summary[f"{method}|{proto}|{task}"] = {
            "n_runs": sum(len(v) for v in seed_scores.values()),
            "n_seeds": len(per_seed),
            "per_seed_mean": per_seed,
            "macro_f1_or_acc_mean": st.mean(vals) if vals else None,
            "macro_f1_or_acc_std": st.pstdev(vals) if len(vals) > 1 else 0.0,
        }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", default=str(PHASE5_RUNS_DIR))
    parser.add_argument("--output", default=str(PHASE5_SUMMARIES_DIR / "baseline_summary.json"))
    args = parser.parse_args()
    runs_dir = Path(args.runs_dir)
    runs = load_runs(runs_dir)
    summary = summarize_layered(runs)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": len(runs)}, f, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
