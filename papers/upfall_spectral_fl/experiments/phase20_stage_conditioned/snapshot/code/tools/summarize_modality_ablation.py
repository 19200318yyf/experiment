"""汇总模态消融：IMU / VIDEO / A0 / A1V / A1I。"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHASE_DIRS = [
    ROOT / "experiments" / "phase3_diagnostic" / "runs",
    ROOT / "experiments" / "phase3_head_ablation" / "runs",
    ROOT / "experiments" / "phase3_modality_ablation" / "runs",
]

LABELS = {
    "IMU": "IMU-only",
    "VIDEO": "Video-only",
    "A0": "Late Concat",
    "A1V": "A1-V (Video+Gate×IMU)",
    "A1": "A1-V (Video+Gate×IMU)",
    "A1I": "A1-I (IMU+Gate×Video)",
}
ORDER = ["IMU", "VIDEO", "A0", "A1V", "A1I"]
SEEDS = [42, 43, 44]


def _norm_variant(v: str) -> str:
    return "A1V" if v == "A1" else v


def load_results() -> dict[tuple[str, str, int], dict]:
    out: dict[tuple[str, str, int], dict] = {}
    for phase_dir in PHASE_DIRS:
        if not phase_dir.exists():
            continue
        for d in phase_dir.iterdir():
            if not d.is_dir():
                continue
            cfg_path = d / "run_config.json"
            res_path = d / "result.json"
            if not cfg_path.exists() or not res_path.exists():
                continue
            cfg = json.loads(cfg_path.read_text())
            res = json.loads(res_path.read_text())
            if cfg.get("rounds", 50) < 50:
                continue
            variant = _norm_variant(cfg["variant"])
            if variant not in ORDER:
                continue
            key = (variant, cfg["algorithm"], cfg["seed"])
            gate_mean = None
            fusion_primary = None
            fstats = res.get("final_fusion_stats") or {}
            if fstats:
                gate_mean = fstats.get("gate_mean")
                fusion_primary = fstats.get("fusion_primary")
            out[key] = {
                "acc": res["best_val_acc"],
                "gate_mean": gate_mean,
                "fusion_primary": fusion_primary,
                "phase": phase_dir.parent.name,
            }
    return out


def fmt_mean_std(vals: list[float]) -> str:
    if not vals:
        return "-"
    if len(vals) == 1:
        return f"{vals[0]:.2f}"
    return f"{st.mean(vals):.2f}±{st.stdev(vals):.2f}"


def main():
    data = load_results()
    print("=== 模态消融 Val best %（mean±std over 3 seeds）===\n")
    print("| 模型 | Centralized | FedAvg | gate_mean (A1V/A1I) |")
    print("| --- | ---: | ---: | ---: |")

    for variant in ORDER:
        cen = [data[(variant, "centralized", s)]["acc"] for s in SEEDS if (variant, "centralized", s) in data]
        fed = [data[(variant, "fedavg", s)]["acc"] for s in SEEDS if (variant, "fedavg", s) in data]
        gates = [
            data[(variant, algo, s)]["gate_mean"]
            for algo in ("centralized", "fedavg")
            for s in SEEDS
            if (variant, algo, s) in data and data[(variant, algo, s)]["gate_mean"] is not None
        ]
        gate_str = fmt_mean_std(gates) if gates else "-"
        print(f"| {LABELS[variant]} | {fmt_mean_std(cen)} | {fmt_mean_std(fed)} | {gate_str} |")

    print("\n=== 逐 seed 明细 ===\n")
    for seed in SEEDS:
        print(f"**seed={seed}**")
        print("| 模型 | Centralized | FedAvg |")
        print("| --- | ---: | ---: |")
        for variant in ORDER:
            cen = data.get((variant, "centralized", seed), {}).get("acc")
            fed = data.get((variant, "fedavg", seed), {}).get("acc")
            fc = f"{cen:.2f}" if cen is not None else "-"
            ff = f"{fed:.2f}" if fed is not None else "-"
            print(f"| {LABELS[variant]} | {fc} | {ff} |")
        print()

    missing = []
    for variant in ORDER:
        for algo in ("centralized", "fedavg"):
            for seed in SEEDS:
                if (variant, algo, seed) not in data:
                    missing.append(f"{variant}/{algo}/s{seed}")
    if missing:
        print(f"缺失 {len(missing)} 条: {', '.join(missing[:12])}{'...' if len(missing) > 12 else ''}")


if __name__ == "__main__":
    main()
