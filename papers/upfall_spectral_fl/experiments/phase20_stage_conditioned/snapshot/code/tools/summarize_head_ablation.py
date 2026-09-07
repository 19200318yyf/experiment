"""汇总 A1(MLP) vs A1L(Linear) 分类头消融。"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "experiments" / "phase3_head_ablation" / "runs"


def load_results() -> dict[tuple[str, str, int], float]:
    out = {}
    if not PHASE.exists():
        return out
    for d in PHASE.iterdir():
        cfg = json.loads((d / "run_config.json").read_text())
        res = json.loads((d / "result.json").read_text())
        if cfg.get("rounds", 50) < 50:
            continue
        key = (cfg["variant"], cfg["algorithm"], cfg["seed"])
        out[key] = res["best_val_acc"]
    return out


def main():
    data = load_results()
    seeds = [42, 43, 44]
    print("=== 分类头消融 Val best % ===\n")
    print("| Seed | A1 MLP cen | A1L Linear cen | Δ | A1 MLP fed | A1L Linear fed | Δ |")
    print("| ---: | ---------: | -------------: | -: | ---------: | -------------: | -: |")
    for seed in seeds:
        a1c = data.get(("A1", "centralized", seed))
        alc = data.get(("A1L", "centralized", seed))
        a1f = data.get(("A1", "fedavg", seed))
        alf = data.get(("A1L", "fedavg", seed))
        fd = lambda a, b: f"{b-a:+.2f}" if a is not None and b is not None else "-"
        fmt = lambda x: f"{x:.2f}" if x is not None else "-"
        print(f"| {seed} | {fmt(a1c)} | {fmt(alc)} | {fd(a1c, alc)} | {fmt(a1f)} | {fmt(alf)} | {fd(a1f, alf)} |")

    for algo in ("centralized", "fedavg"):
        d = []
        for seed in seeds:
            a1 = data.get(("A1", algo, seed))
            al = data.get(("A1L", algo, seed))
            if a1 is not None and al is not None:
                d.append(al - a1)
        if d:
            print(f"\n{algo} A1L−A1: mean={st.mean(d):+.2f}%  seeds={d}")


if __name__ == "__main__":
    main()
