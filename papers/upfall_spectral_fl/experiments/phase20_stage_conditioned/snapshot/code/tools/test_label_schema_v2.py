"""label_schema_v2 单元测试。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from paths import LABEL_SCHEMA_V2, POSITIVE_LABEL_V2
from sensor_io import binary_label, binary_label_v2


def test_binary_label_v2_mapping():
    for act in range(1, 6):
        assert binary_label_v2(act) == 1, f"Activity {act} 应为跌倒(1)"
    for act in range(6, 12):
        assert binary_label_v2(act) == 0, f"Activity {act} 应为 ADL(0)"


def test_v1_unchanged():
    for act in range(1, 6):
        assert binary_label(act) == 0
    for act in range(6, 12):
        assert binary_label(act) == 1


def test_positive_label_constants():
    assert POSITIVE_LABEL_V2 == 1
    assert LABEL_SCHEMA_V2 == "fall_positive_v2"


def test_auc_positive_index():
  logits = np.array([[0.5, 2.0], [3.0, 0.1]], dtype=np.float32)
  exp = np.exp(logits - logits.max(axis=1, keepdims=True))
  probs = exp / exp.sum(axis=1, keepdims=True)
  fall_prob = probs[:, POSITIVE_LABEL_V2]
  assert fall_prob.shape == (2,)
  assert fall_prob[0] > 0.5
  assert fall_prob[1] < 0.5


def run_all():
    test_binary_label_v2_mapping()
    test_v1_unchanged()
    test_positive_label_constants()
    test_auc_positive_index()
    print("test_label_schema_v2: 全部通过")


if __name__ == "__main__":
    run_all()
