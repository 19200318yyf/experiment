"""协议完整性测试：防数据泄漏。"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from constants import ALL_SUBJECTS, DEV_TEST_TRIALS
from fold_utils import load_subject_folds
from paths import DATA_DIR, MANIFEST_DIR, PROTOCOL_DEV_V2


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def check_no_event_duplicates(rows: list[dict], context: str) -> None:
    ids = [r["event_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise AssertionError(f"{context}: event_id 重复")


def check_dev_no_trial3(rows: list[dict], context: str) -> None:
    for r in rows:
        if str(r.get("trial")) == "3" or r.get("trial") == 3:
            raise AssertionError(f"{context}: dev 协议不应包含 Trial 3")


def check_heldout_b0(manifest_path: Path) -> None:
    rows = load_jsonl(manifest_path)
    check_no_event_duplicates(rows, str(manifest_path))
    train_sub = {r["subject"] for r in rows if r["split"] == "train"}
    test_sub = {r["subject"] for r in rows if r["split"] == "test"}
    if train_sub & test_sub:
        raise AssertionError(f"{manifest_path}: train∩test 受试者非空 {train_sub & test_sub}")
    for r in rows:
        if r["split"] == "train" and str(r["trial"]) not in ("1", "2"):
            raise AssertionError(f"{manifest_path}: B0 train 应仅 T1+T2")
        if r["split"] == "test" and str(r["trial"]) != "3":
            raise AssertionError(f"{manifest_path}: B0 test 应仅 T3")


def check_heldout_b1(manifest_path: Path) -> None:
    rows = load_jsonl(manifest_path)
    check_no_event_duplicates(rows, str(manifest_path))
    train_sub = {r["subject"] for r in rows if r["split"] == "train"}
    adapt_sub = {r["subject"] for r in rows if r["split"] == "adapt"}
    val_sub = {r["subject"] for r in rows if r["split"] == "val"}
    test_sub = {r["subject"] for r in rows if r["split"] == "test"}
    if train_sub & test_sub:
        raise AssertionError(f"{manifest_path}: train∩test 受试者非空")
    if train_sub & adapt_sub:
        raise AssertionError(f"{manifest_path}: train∩adapt 受试者非空")
    # B1：adapt/val/test 为同一批 held-out 受试者，不同 trial
    if adapt_sub != test_sub or val_sub != test_sub:
        raise AssertionError(f"{manifest_path}: held-out 受试者集不一致 adapt={adapt_sub} val={val_sub} test={test_sub}")
    adapt_ids = {r["event_id"] for r in rows if r["split"] == "adapt"}
    test_ids = {r["event_id"] for r in rows if r["split"] == "test"}
    if adapt_ids & test_ids:
        raise AssertionError(f"{manifest_path}: adapt 与 test 的 event_id 重叠")
    for r in rows:
        if r["split"] == "adapt" and str(r["trial"]) != "1":
            raise AssertionError(f"{manifest_path}: adapt 应仅 Trial 1")
        if r["split"] == "val" and str(r["trial"]) != "2":
            raise AssertionError(f"{manifest_path}: val 应仅 Trial 2")
        if r["split"] == "test" and str(r["trial"]) != "3":
            raise AssertionError(f"{manifest_path}: test 应仅 Trial 3")


def check_pkl_matches_manifest(manifest_path: Path, pkl_root: Path) -> None:
    rows = load_jsonl(manifest_path)
    by_split: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        by_split[r["split"]].add(r["event_id"])
    for split, expected_ids in by_split.items():
        pkl_path = pkl_root / f"{split}.pkl"
        if not pkl_path.exists():
            raise AssertionError(f"缺少 pkl: {pkl_path}")
        with open(pkl_path, "rb") as f:
            samples = pickle.load(f)
        pkl_ids = {s["event_id"] for s in samples}
        if not expected_ids.issubset(pkl_ids):
            missing = expected_ids - pkl_ids
            raise AssertionError(f"{pkl_path}: 缺少 event_id {list(missing)[:5]}")


def check_v1_untouched(v1_snapshot: Path | None) -> None:
    if v1_snapshot is None or not v1_snapshot.exists():
        return
    with open(v1_snapshot, encoding="utf-8") as f:
        snapshot = json.load(f)
    for rel, mtime in snapshot.items():
        p = DATA_DIR / rel
        if p.exists() and int(p.stat().st_mtime) != mtime:
            raise AssertionError(f"v1 文件被修改: {rel}")


def snapshot_v1_mtimes(out_path: Path) -> None:
    """保存 v1 proposed pkl 的 mtime 快照。"""
    snapshot = {}
    for proto in ("protocol_dev_v1", "protocol_final_v1"):
        proposed = DATA_DIR / proto / "proposed"
        if not proposed.exists():
            continue
        for pkl in proposed.glob("*.pkl"):
            rel = str(pkl.relative_to(DATA_DIR))
            snapshot[rel] = int(pkl.stat().st_mtime)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, indent=2)
    print(f"v1 快照已保存: {out_path} ({len(snapshot)} 文件)")


def run_checks(v1_snapshot: Path | None = None) -> None:
    load_subject_folds()
    check_v1_untouched(v1_snapshot)

    dev_v2 = MANIFEST_DIR / "events_dev_v2_fallpos.jsonl"
    if dev_v2.exists():
        rows = load_jsonl(dev_v2)
        check_no_event_duplicates(rows, "dev_v2")
        check_dev_no_trial3(rows, "dev_v2")

    for fold in range(5):
        for ep in ("heldout_b0", "heldout_b1"):
            mp = MANIFEST_DIR / f"events_{ep}_fold{fold}_v2.jsonl"
            if not mp.exists():
                continue
            if ep == "heldout_b0":
                check_heldout_b0(mp)
            else:
                check_heldout_b1(mp)
            proto_dir = f"protocol_{ep}_fold{fold}_v2_fallpos"
            pkl_root = DATA_DIR / proto_dir / "proposed"
            if pkl_root.exists():
                check_pkl_matches_manifest(mp, pkl_root)

    dev_pkl = DATA_DIR / PROTOCOL_DEV_V2 / "proposed"
    dev_manifest = MANIFEST_DIR / "events_dev_v2_fallpos.jsonl"
    if dev_pkl.exists() and dev_manifest.exists():
        check_pkl_matches_manifest(dev_manifest, dev_pkl)

    print("test_protocol_integrity: 全部通过")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot-v1", action="store_true", help="保存 v1 mtime 快照")
    parser.add_argument("--v1-snapshot", default=str(DATA_DIR.parent / "experiments" / "phase5_baselines" / "v1_mtime_snapshot.json"))
    args = parser.parse_args()
    snap = Path(args.v1_snapshot)
    if args.snapshot_v1:
        snapshot_v1_mtimes(snap)
    run_checks(snap if snap.exists() else None)


if __name__ == "__main__":
    main()
