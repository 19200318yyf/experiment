"""协议冒烟验收：样本数、划分隔离、Trial3 在 dev 不可加载。"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

from paths import DATA_DIR, MANIFEST_DIR, PROTOCOL_DEV, PROTOCOL_FINAL


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def check_manifest():
    errors = []
    with open(MANIFEST_DIR / "stats.json", encoding="utf-8") as f:
        stats = json.load(f)

    dev_rows = load_jsonl(MANIFEST_DIR / "events_dev_v1.jsonl")
    dev_splits = Counter(r["split"] for r in dev_rows)
    if "test" in dev_splits:
        errors.append("dev manifest 含 test split，违反协议")
    if dev_splits.get("train", 0) == 0 or dev_splits.get("val", 0) == 0:
        errors.append("dev manifest train/val 为空")

    # 用 manifest stats 中的 per_client 作为期望（允许 Subject8 等缺 trial）
    dev_per_client = stats["dev_v1"]["per_client"]
    for key, counts in dev_per_client.items():
        subject = int(key.split("_")[1])
        cid = dev_rows[0]["client_id"]  # placeholder
        # 从 rows 反查 client_id
        for r in dev_rows:
            if r["subject"] == subject:
                cid = r["client_id"]
                break
        # 实际计数
        actual = Counter(r["split"] for r in dev_rows if r["subject"] == subject)
        if actual.get("train", 0) != counts.get("train", 0):
            errors.append(f"subject {subject} dev train={actual.get('train',0)} 期望 {counts.get('train')}")
        if actual.get("val", 0) != counts.get("val", 0):
            errors.append(f"subject {subject} dev val={actual.get('val',0)} 期望 {counts.get('val')}")

    final_rows = load_jsonl(MANIFEST_DIR / "events_final_v1.jsonl")
    final_per_client = stats["final_v1"]["per_client"]
    for key, counts in final_per_client.items():
        subject = int(key.split("_")[1])
        actual_train = sum(1 for r in final_rows if r["subject"] == subject and r["split"] == "train")
        if actual_train != counts.get("train", 0):
            errors.append(f"subject {subject} final train={actual_train} 期望 {counts.get('train')}")

    return errors, {"dev_splits": dict(dev_splits), "stats_note": "允许数据集固有缺 trial（如 Subject8 Activity11）"}


def check_flfd_dev():
    errors = []
    base = DATA_DIR / PROTOCOL_DEV / "flfd" / "TS+C1"
    if (base / "test.pkl").exists():
        errors.append("dev flfd 存在 test.pkl，违反协议")
    for split in ["train", "val"]:
        path = base / f"{split}.pkl"
        if not path.exists():
            errors.append(f"缺少 {path}")
            continue
        with open(path, "rb") as f:
            data = pickle.load(f)
        if not data:
            errors.append(f"{split} 为空")
    return errors


def check_final_integrity_only():
    """Phase0：仅校验 final test 可加载与维度，不输出分类指标。"""
    path = DATA_DIR / PROTOCOL_FINAL / "flfd" / "TS+C1" / "test.pkl"
    if not path.exists():
        return ["final test.pkl 不存在，跳过完整性校验"]
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not data:
        return ["final test 为空"]
    t = data[0]["tensor"]
    if t.shape != (3, 70, 70):
        return [f"tensor 维度错误: {t.shape}"]
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-final-load", action="store_true")
    args = parser.parse_args()

    all_errors = []
    e, info = check_manifest()
    all_errors.extend(e)
    all_errors.extend(check_flfd_dev())
    if args.check_final_load:
        all_errors.extend(check_final_integrity_only())

    print(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    if all_errors:
        print("验收失败:")
        for err in all_errors:
            print(f"  - {err}")
        sys.exit(1)
    print("验收通过")


if __name__ == "__main__":
    main()
