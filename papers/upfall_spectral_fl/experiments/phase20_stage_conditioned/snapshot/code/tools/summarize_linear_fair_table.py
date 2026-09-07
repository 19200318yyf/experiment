"""汇总阶段1 Linear 公平表结果。"""
from __future__ import annotations

import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PHASE = ROOT / "experiments" / "phase3_linear_fair_table" / "runs"

LABELS = {
    "IMUL": "IMU-only-L",
    "VIDEOL": "Video-only-L",
    "A0L": "Late-Concat-L",
    "A1L": "A1L-V",
    "A1LI": "A1L-I",
}
ORDER = ["IMUL", "VIDEOL", "A0L", "A1L", "A1LI"]
SEEDS = [42, 43, 44]


def load_results() -> dict[tuple[str, str, int], dict]:
    out: dict[tuple[str, str, int], dict] = {}
    if not PHASE.exists():
        return out
    for d in PHASE.iterdir():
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
        if not cfg.get("save_artifacts"):
            continue
        key = (cfg["variant"], cfg["algorithm"], cfg["seed"])
        bvm = res.get("best_val_metrics") or {}
        out[key] = {
            "acc": res.get("best_val_acc"),
            "best_round": res.get("best_round"),
            "macro_f1": bvm.get("macro_f1"),
            "gate_mean": res.get("gate_mean"),
            "gate_std": res.get("gate_std"),
            "run_dir": str(d),
            "has_ckpt": (d / "best_model.pt").exists(),
            "has_preds": (d / "val_predictions.json").exists(),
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
    print("=== Linear 公平表 Val best %（mean±std, 3 seeds）===\n")
    print("| 模型 | Centralized | FedAvg | macro-F1 (Fed) | gate_mean |")
    print("| --- | ---: | ---: | ---: | ---: |")

    for variant in ORDER:
        cen = [data[(variant, "centralized", s)]["acc"] for s in SEEDS if (variant, "centralized", s) in data]
        fed = [data[(variant, "fedavg", s)]["acc"] for s in SEEDS if (variant, "fedavg", s) in data]
        f1s = [
            data[(variant, "fedavg", s)]["macro_f1"]
            for s in SEEDS
            if (variant, "fedavg", s) in data and data[(variant, "fedavg", s)]["macro_f1"] is not None
        ]
        gates = [
            data[(variant, algo, s)]["gate_mean"]
            for algo in ("centralized", "fedavg")
            for s in SEEDS
            if (variant, algo, s) in data and data[(variant, algo, s)]["gate_mean"] is not None
        ]
        print(
            f"| {LABELS[variant]} | {fmt_mean_std(cen)} | {fmt_mean_std(fed)} | "
            f"{fmt_mean_std(f1s)} | {fmt_mean_std(gates) if gates else '-'} |"
        )

    print("\n=== 判断辅助 ===\n")
    imu_fed = fmt_mean_std([data[("IMUL", "fedavg", s)]["acc"] for s in SEEDS if ("IMUL", "fedavg", s) in data])
    vid_fed = fmt_mean_std([data[("VIDEOL", "fedavg", s)]["acc"] for s in SEEDS if ("VIDEOL", "fedavg", s) in data])
    a0_fed = fmt_mean_std([data[("A0L", "fedavg", s)]["acc"] for s in SEEDS if ("A0L", "fedavg", s) in data])
    a1v_fed = fmt_mean_std([data[("A1L", "fedavg", s)]["acc"] for s in SEEDS if ("A1L", "fedavg", s) in data])
    a1i_fed = fmt_mean_std([data[("A1LI", "fedavg", s)]["acc"] for s in SEEDS if ("A1LI", "fedavg", s) in data])
    print(f"- FedAvg 单模态：IMU={imu_fed}，Video={vid_fed}")
    print(f"- FedAvg Late-Concat-L = {a0_fed}")
    print(f"- FedAvg A1L-V = {a1v_fed}，A1L-I = {a1i_fed}")

    print("\n=== 逐 seed（FedAvg）===\n")
    print("| Seed | IMUL | VIDEOL | A0L | A1L-V | A1L-I |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for seed in SEEDS:
        row = []
        for v in ORDER:
            acc = data.get((v, "fedavg", seed), {}).get("acc")
            row.append(f"{acc:.2f}" if acc is not None else "-")
        print(f"| {seed} | {' | '.join(row)} |")

    missing = []
    for variant in ORDER:
        for algo in ("centralized", "fedavg"):
            for seed in SEEDS:
                if (variant, algo, seed) not in data:
                    missing.append(f"{variant}/{algo}/s{seed}")
    if missing:
        print(f"\n缺失 {len(missing)} 条: {', '.join(missing)}")


if __name__ == "__main__":
    main()
