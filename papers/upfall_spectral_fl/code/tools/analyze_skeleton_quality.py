"""骨架质量统计：有效帧率、关节置信度、检测失败比例。"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from paths import DATA_DIR, MANIFEST_DIR, PROTOCOL_DEV, PROTOCOL_FINAL


def load_manifest_event_ids(protocol_name: str) -> list[str]:
    fname = "events_dev_v1.jsonl" if protocol_name == PROTOCOL_DEV else "events_final_v1.jsonl"
    path = MANIFEST_DIR / fname
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids.append(row["event_id"])
    return ids


def analyze(feature_path: Path, output_path: Path | None = None):
    with open(feature_path, "rb") as f:
        feats: dict = pickle.load(f)

    valid_ratios = []
    interp_ratios = []
    per_joint_conf = []
    low_valid_events = []
    for eid, item in feats.items():
        joints = item["joints"]
        valid_ratios.append(float(item.get("valid_ratio", 0.0)))
        interp_ratios.append(float(item.get("interp_ratio", 0.0)))
        per_joint_conf.append(joints[..., 2].mean())
        if item.get("valid_ratio", 0.0) < 0.5:
            low_valid_events.append(eid)

    stats = {
        "total_events": len(feats),
        "valid_ratio_mean": float(np.mean(valid_ratios)) if valid_ratios else 0.0,
        "valid_ratio_std": float(np.std(valid_ratios)) if valid_ratios else 0.0,
        "valid_ratio_min": float(np.min(valid_ratios)) if valid_ratios else 0.0,
        "interp_ratio_mean": float(np.mean(interp_ratios)) if interp_ratios else 0.0,
        "joint_conf_mean": float(np.mean(per_joint_conf)) if per_joint_conf else 0.0,
        "low_valid_event_count": len(low_valid_events),
        "low_valid_event_ratio": len(low_valid_events) / max(len(feats), 1),
        "low_valid_examples": low_valid_events[:20],
    }

    for protocol in (PROTOCOL_DEV, PROTOCOL_FINAL):
        manifest_ids = set(load_manifest_event_ids(protocol))
        covered = [eid for eid in manifest_ids if eid in feats]
        stats[f"{protocol}_manifest_events"] = len(manifest_ids)
        stats[f"{protocol}_covered_events"] = len(covered)
        stats[f"{protocol}_coverage_ratio"] = len(covered) / max(len(manifest_ids), 1)

    text = json.dumps(stats, indent=2, ensure_ascii=False)
    print(text)
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text, encoding="utf-8")
        print(f"已保存 -> {output_path}")
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--feature-path",
        default=str(DATA_DIR / "features" / "skeleton_mediapipe_pose_v1" / "skeleton_features.pkl"),
    )
    parser.add_argument(
        "--output",
        default=str(DATA_DIR / "features" / "skeleton_mediapipe_pose_v1" / "quality_stats.json"),
    )
    args = parser.parse_args()
    analyze(Path(args.feature_path), Path(args.output))


if __name__ == "__main__":
    main()
