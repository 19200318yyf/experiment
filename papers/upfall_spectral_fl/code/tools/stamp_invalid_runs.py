"""为 v1 批次实验 result.json 写入 validity 标记。"""
from __future__ import annotations

import json
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[2]
EXPERIMENTS = WORKSPACE / "experiments"

FED_ALGORITHMS = {"fedavg", "fedprox", "scaffold"}


def classify(run_dir: Path) -> str:
    cfg_path = run_dir / "run_config.json"
    if not cfg_path.exists():
        return "unknown"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    algo = cfg.get("algorithm", "")
    phase = cfg.get("phase", run_dir.name)

    if algo in FED_ALGORITHMS:
        return "invalid_aggregation_v1"
    if algo == "centralized" and phase == "phase0_protocol":
        return "engineering_smoke"
    if algo == "centralized":
        return "valid_centralized_v1"
    return "unknown"


def main():
    count = 0
    for result_path in sorted(EXPERIMENTS.rglob("result.json")):
        if "runs" not in result_path.parts:
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if result.get("trainer_version") == "v2_correct_aggregation":
            continue
        run_dir = result_path.parent
        validity = classify(run_dir)
        result["validity"] = validity
        result["invalid_reason"] = (
            "FedAvg 累计分母权重错误；BN buffer 未聚合；final 无 Val 误选第 1 轮"
            if validity == "invalid_aggregation_v1"
            else None
        )
        result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        count += 1
        print(f"{validity}: {run_dir.name}")
    print(f"已标记 {count} 个 run")


if __name__ == "__main__":
    main()
