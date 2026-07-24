"""汇总 Towards VLM runs。"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[2] / "code"
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from paths import EXPERIMENTS_DIR, SUMMARIES_DIR  # noqa: E402
from vlm.frame_utils import default_input_frames  # noqa: E402


def _collect_run_dirs() -> list[Path]:
    dirs = []
    for phase in EXPERIMENTS_DIR.iterdir():
        runs = phase / "runs"
        if runs.is_dir():
            dirs.extend(p for p in runs.iterdir() if p.is_dir())
    return sorted(dirs)


def _resolve_input_frames(config: dict) -> int:
    if config.get("input_frames") is not None:
        return int(config["input_frames"])
    method = config.get("method") or ""
    return default_input_frames(method)


def _load_run(run_dir: Path) -> dict | None:
    rp = run_dir / "result.json"
    cp = run_dir / "run_config.json"
    if not rp.exists():
        return None
    with open(rp, encoding="utf-8") as f:
        result = json.load(f)
    config = {}
    if cp.exists():
        with open(cp, encoding="utf-8") as f:
            config = json.load(f)
    if config.get("heuristic_fallback"):
        return None
    if config.get("tier") == "adapted_sft" and not config.get("checkpoint"):
        return None
    vm = result.get("val_metrics") or {}
    method = config.get("method") or result.get("method")
    return {
        "run_dir": str(run_dir),
        "method": method,
        "tier": config.get("tier") or result.get("tier"),
        "task": config.get("task") or result.get("task"),
        "seed": config.get("seed"),
        "smoke": config.get("smoke", False),
        "input_frames": _resolve_input_frames(config),
        "caption_source": config.get("caption_source") or "template_v1",
        "assistant_mode": config.get("assistant_mode") or "template_thinking",
        "class_weight": config.get("class_weight") or "",
        "macro_f1": vm.get("macro_f1"),
        "fall_f1": vm.get("fall_f1"),
        "fall_recall": vm.get("fall_recall"),
        "fall_precision": vm.get("fall_precision"),
        "accuracy": vm.get("accuracy"),
        "parse_fail_rate": vm.get("parse_fail_rate"),
    }


def summarize() -> dict:
    rows = []
    for d in _collect_run_dirs():
        r = _load_run(d)
        if r and not r.get("smoke"):
            rows.append(r)

    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        buckets[
            (
                r["method"],
                r["tier"],
                r["task"],
                r["input_frames"],
                r["assistant_mode"],
                r["caption_source"],
                r["class_weight"],
            )
        ].append(r)

    summary = {}
    for key, items in buckets.items():
        method, tier, task, input_frames, assistant_mode, caption_source, class_weight = key
        bucket_key = (
            f"{method}|{tier}|{task}|f{input_frames}|{assistant_mode}|{caption_source}|{class_weight}"
        )
        if tier == "adapted_sft":
            by_seed = defaultdict(list)
            for it in items:
                if it["seed"] is not None:
                    by_seed[it["seed"]].append(it)
            seeds_used = sorted(by_seed)

            def _latest_per_seed(seed: int) -> dict:
                return max(by_seed[seed], key=lambda x: x["run_dir"])

            def _mean_std(field):
                vals = [
                    _latest_per_seed(s)[field]
                    for s in seeds_used
                    if _latest_per_seed(s).get(field) is not None
                ]
                if not vals:
                    return None, None
                return st.mean(vals), st.pstdev(vals) if len(vals) > 1 else 0.0

            mf_m, mf_s = _mean_std("macro_f1")
            ff_m, ff_s = _mean_std("fall_f1")
            fr_m, fr_s = _mean_std("fall_recall")
            fp_m, fp_s = _mean_std("fall_precision")
            pfr_m, pfr_s = _mean_std("parse_fail_rate")
            summary[bucket_key] = {
                "n_runs": len(items),
                "n_seeds": len(seeds_used),
                "input_frames": input_frames,
                "assistant_mode": assistant_mode,
                "caption_source": caption_source,
                "class_weight": class_weight or None,
                "macro_f1_mean": mf_m,
                "macro_f1_std": mf_s,
                "fall_f1_mean": ff_m,
                "fall_f1_std": ff_s,
                "fall_recall_mean": fr_m,
                "fall_recall_std": fr_s,
                "fall_precision_mean": fp_m,
                "fall_precision_std": fp_s,
                "parse_fail_rate_mean": pfr_m,
                "parse_fail_rate_std": pfr_s,
            }
        else:
            it = items[-1]
            summary[bucket_key] = {
                "n_runs": len(items),
                "input_frames": input_frames,
                "assistant_mode": assistant_mode,
                "caption_source": caption_source,
                "class_weight": class_weight or None,
                "macro_f1": it.get("macro_f1"),
                "fall_f1": it.get("fall_f1"),
                "fall_recall": it.get("fall_recall"),
                "fall_precision": it.get("fall_precision"),
                "parse_fail_rate": it.get("parse_fail_rate"),
            }
    return {"summary": summary, "runs": len(rows), "details": rows}


def write_csv(summary: dict, out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Method", "Tier", "Task", "InputFrames", "AssistantMode", "CaptionSource",
            "ClassWeight", "Fall-F1", "Fall Recall", "Fall Precision", "Macro-F1",
            "ParseFailRate", "Note",
        ])
        for key, val in sorted(summary["summary"].items()):
            parts = key.split("|")
            method, tier, task = parts[0], parts[1], parts[2]
            input_frames = val.get("input_frames", parts[3].replace("f", "") if len(parts) > 3 else "")
            assistant_mode = val.get("assistant_mode", parts[4] if len(parts) > 4 else "template_thinking")
            caption_source = val.get("caption_source", parts[5] if len(parts) > 5 else "template_v1")
            class_weight = val.get("class_weight") or (parts[6] if len(parts) > 6 else "")
            if "fall_f1_mean" in val:
                note = f"n_seeds={val.get('n_seeds')}"
                w.writerow([
                    method, tier, task, input_frames, assistant_mode, caption_source,
                    class_weight or "",
                    f"{(val.get('fall_f1_mean') or 0):.2f}±{(val.get('fall_f1_std') or 0):.2f}",
                    f"{(val.get('fall_recall_mean') or 0):.2f}±{(val.get('fall_recall_std') or 0):.2f}",
                    f"{(val.get('fall_precision_mean') or 0):.2f}±{(val.get('fall_precision_std') or 0):.2f}",
                    f"{(val.get('macro_f1_mean') or 0):.2f}±{(val.get('macro_f1_std') or 0):.2f}",
                    f"{(val.get('parse_fail_rate_mean') or 0):.4f}",
                    note,
                ])
            else:
                w.writerow([
                    method, tier, task, input_frames, assistant_mode, caption_source,
                    class_weight or "",
                    f"{(val.get('fall_f1') or 0):.2f}",
                    f"{(val.get('fall_recall') or 0):.2f}",
                    f"{(val.get('fall_precision') or 0):.2f}",
                    f"{(val.get('macro_f1') or 0):.2f}",
                    f"{(val.get('parse_fail_rate') or 0):.4f}",
                    "zeroshot single",
                ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(SUMMARIES_DIR / "vlm_baseline_summary.json"))
    parser.add_argument("--csv", default=str(SUMMARIES_DIR / "vlm_baseline_table.csv"))
    args = parser.parse_args()
    out = summarize()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    write_csv(out, Path(args.csv))
    print(json.dumps(out["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
