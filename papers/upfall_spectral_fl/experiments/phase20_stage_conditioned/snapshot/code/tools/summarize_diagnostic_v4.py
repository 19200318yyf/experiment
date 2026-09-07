"""汇总 A1 与 A3-v4 逐 seed 配对差值。"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments"
A1_PHASE = "phase3_diagnostic"
A3_PHASE = "phase3_diagnostic_v4"
A3_MODEL = "A3_v4_detach_bounded_beta_rms"


def load_best(phase: str, variant: str, algo: str, seed: int, model_version: str | None = None) -> float | None:
    phase_dir = EXP / phase / "runs"
    if not phase_dir.exists():
        return None
    for run_dir in sorted(phase_dir.iterdir()):
        cfg_path = run_dir / "run_config.json"
        res_path = run_dir / "result.json"
        if not cfg_path.exists() or not res_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        res = json.loads(res_path.read_text(encoding="utf-8"))
        if cfg.get("variant") != variant or cfg.get("algorithm") != algo or cfg.get("seed") != seed:
            continue
        if cfg.get("rounds", 50) < 50:
            continue
        if model_version and res.get("model_version") != model_version:
            continue
        if not model_version and phase == A1_PHASE:
            return res.get("best_val_acc")
        if model_version and res.get("model_version") == model_version:
            return res.get("best_val_acc")
    return None


def fmt(v: float | None) -> str:
    return f"{v:.2f}" if v is not None else "-"


def fdelta(a: float | None, b: float | None) -> str:
    if a is None or b is None:
        return "-"
    return f"{b - a:+.2f}"


def main():
    seeds = [42, 43, 44]
    print("=== A1 vs A3-v4 配对差值（Val best %）===\n")
    print("| Seed | A1 Central | A3-v4 Central | Δ | A1 FedAvg | A3-v4 FedAvg | Δ |")
    print("| ---: | ---------: | ------------: | -: | --------: | -----------: | -: |")
    cen_deltas, fed_deltas = [], []
    for seed in seeds:
        a1_c = load_best(A1_PHASE, "A1", "centralized", seed)
        a3_c = load_best(A3_PHASE, "A3", "centralized", seed, A3_MODEL)
        a1_f = load_best(A1_PHASE, "A1", "fedavg", seed)
        a3_f = load_best(A3_PHASE, "A3", "fedavg", seed, A3_MODEL)
        if a1_c is not None and a3_c is not None:
            cen_deltas.append(a3_c - a1_c)
        if a1_f is not None and a3_f is not None:
            fed_deltas.append(a3_f - a1_f)
        print(
            f"| {seed} | {fmt(a1_c)} | {fmt(a3_c)} | {fdelta(a1_c, a3_c)} | "
            f"{fmt(a1_f)} | {fmt(a3_f)} | {fdelta(a1_f, a3_f)} |"
        )

    if fed_deltas:
        import statistics as st
        print(f"\nFedAvg Δ 均值: {st.mean(fed_deltas):+.2f}%  (n={len(fed_deltas)})")
        print(f"FedAvg 正提升 seed 数: {sum(1 for d in fed_deltas if d > 0)}/{len(fed_deltas)}")
    if cen_deltas:
        import statistics as st
        print(f"Centralized Δ 均值: {st.mean(cen_deltas):+.2f}%  (n={len(cen_deltas)})")


if __name__ == "__main__":
    main()
