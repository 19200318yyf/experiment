"""汇总 A1（v2 诊断）与 A2/A3（v3 诊断）的逐 seed 配对差值。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"


def load_runs(phase: str, model_version: str | None = None) -> dict[tuple[str, str, int], float]:
    out = {}
    phase_dir = EXP / phase / "runs"
    if not phase_dir.exists():
        return out
    for run_dir in phase_dir.iterdir():
        cfg_path = run_dir / "run_config.json"
        res_path = run_dir / "result.json"
        if not cfg_path.exists() or not res_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())
        res = json.loads(res_path.read_text())
        if model_version and res.get("model_version") != model_version:
            continue
        if cfg.get("protocol") != "dev":
            continue
        key = (cfg["variant"], cfg["algorithm"], cfg["seed"])
        out[key] = res.get("best_val_acc", 0.0)
    return out


def main():
    a1_runs = load_runs("phase3_diagnostic")  # A1 v2，无 model_version
    v3_runs = load_runs("phase3_diagnostic_v3", "v3_segment_fft")

    seeds = [42, 43, 44]
    algos = ["centralized", "fedavg"]
    print("=== 逐 seed 配对差值（Val best %）===\n")
    for algo in algos:
        print(f"## {algo}")
        print("| Seed | A1 | A2 | A2−A1 | A3 | A3−A1 |")
        print("| ---: | -: | -: | ----: | -: | ----: |")
        for seed in seeds:
            a1 = a1_runs.get(("A1", algo, seed))
            a2 = v3_runs.get(("A2", algo, seed))
            a3 = v3_runs.get(("A3", algo, seed))
            d2 = (a2 - a1) if a1 is not None and a2 is not None else None
            d3 = (a3 - a1) if a1 is not None and a3 is not None else None
            fmt = lambda x: f"{x:.2f}" if x is not None else "-"
            fd = lambda x: f"{x:+.2f}" if x is not None else "-"
            print(f"| {seed} | {fmt(a1)} | {fmt(a2)} | {fd(d2)} | {fmt(a3)} | {fd(d3)} |")
        print()


if __name__ == "__main__":
    main()
