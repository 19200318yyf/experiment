"""加载 subject_folds_v1.json 并校验折划分。"""
from __future__ import annotations

import json
from pathlib import Path

from constants import ALL_SUBJECTS
from paths import MANIFEST_DIR

FOLDS_PATH = MANIFEST_DIR / "subject_folds_v1.json"


def load_subject_folds(path: Path | None = None) -> dict:
    p = path or FOLDS_PATH
    with open(p, encoding="utf-8") as f:
        data = json.load(f)
    validate_folds(data)
    return data


def validate_folds(data: dict) -> None:
    folds = data["folds"]
    n_folds = data.get("n_folds", len(folds))
    test_per = data.get("test_per_fold", 3)
    train_per = data.get("train_per_fold", 12)
    all_test: list[int] = []
    for i in range(n_folds):
        key = f"fold_{i}"
        if key not in folds:
            raise ValueError(f"缺少 {key}")
        test = folds[key]["test"]
        train = folds[key]["train"]
        if len(test) != test_per:
            raise ValueError(f"{key} test 数量应为 {test_per}，实际 {len(test)}")
        if len(train) != train_per:
            raise ValueError(f"{key} train 数量应为 {train_per}，实际 {len(train)}")
        if set(test) & set(train):
            raise ValueError(f"{key} train 与 test 受试者重叠")
        all_test.extend(test)
    if sorted(all_test) != sorted(ALL_SUBJECTS):
        raise ValueError(
            f"5 折测试集应覆盖全部 {len(ALL_SUBJECTS)} 名受试者各一次，"
            f"实际 test 列表={sorted(all_test)}"
        )


def get_fold_subjects(fold: int, path: Path | None = None) -> tuple[list[int], list[int]]:
    data = load_subject_folds(path)
    key = f"fold_{fold}"
    if key not in data["folds"]:
        raise ValueError(f"无效 fold={fold}")
    entry = data["folds"][key]
    return list(entry["train"]), list(entry["test"])
