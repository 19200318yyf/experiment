"""A1/A2/A3 底座公平初始化、段内 FFT、A3-v4 beta=0 等价性测试。"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import torch

PROPOSED = Path(__file__).resolve().parents[1] / "proposed"
if str(PROPOSED) not in sys.path:
    sys.path.insert(0, str(PROPOSED))

from fusion_models import (
    CrossModalSpectralFusion,
    TemporalGateBase,
    build_fusion_model,
    segment_cross_spectrum,
    split_segments,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _assert_base_equal(a, b, label: str):
    base_a = TemporalGateBase.base_state_dict(a)
    base_b = TemporalGateBase.base_state_dict(b)
    assert base_a.keys() == base_b.keys()
    for k in base_a:
        assert torch.equal(base_a[k], base_b[k]), f"{label} 底座参数不一致: {k}"


def test_same_seed_a1_a2_a3_base_identical():
    seed = 42
    num_classes = 11
    set_seed(seed)
    a1 = build_fusion_model("A1", num_classes)
    set_seed(seed)
    a2 = build_fusion_model("A2", num_classes)
    set_seed(seed)
    a3 = build_fusion_model("A3", num_classes)
    _assert_base_equal(a1, a2, "A1/A2")
    _assert_base_equal(a1, a3, "A1/A3")


def test_a3_beta_zero_matches_a1_output():
    seed = 42
    num_classes = 11
    set_seed(seed)
    a1 = build_fusion_model("A1", num_classes)
    set_seed(seed)
    a3 = build_fusion_model("A3", num_classes)

    a1.eval()
    a3.eval()
    assert a3.raw_beta.item() == 0.0
    assert abs(a3.bounded_beta().item()) < 1e-7

    imu = torch.randn(4, 100, 6)
    camera = torch.randn(4, 50, 1280)
    with torch.no_grad():
        out1 = a1(imu, camera)
        out3 = a3(imu, camera)
    assert torch.allclose(out1, out3, atol=1e-5), "beta=0 且 eval() 时 A3 输出应与 A1 一致"


def test_a3_beta_bounded():
    m = build_fusion_model("A3", 11)
    m.raw_beta.data.fill_(100.0)
    assert abs(m.bounded_beta().item() - CrossModalSpectralFusion.BETA_MAX) < 1e-5
    m.raw_beta.data.fill_(-100.0)
    assert abs(m.bounded_beta().item() + CrossModalSpectralFusion.BETA_MAX) < 1e-5


def test_segment_fft_axis_is_eight_steps_not_four_segments():
    x = torch.randn(2, 32, 128)
    seg = split_segments(x, 4)
    r_f = torch.fft.rfft(seg.float(), dim=2)
    assert r_f.shape == (2, 4, 5, 128)
    pooled = seg.mean(dim=2)
    wrong_f = torch.fft.rfft(pooled.float(), dim=1)
    assert wrong_f.shape[1] == 3


def test_a3_forward_uses_segment_internal_fft():
    import fusion_models as fm

    model = build_fusion_model("A3", 11)
    model.eval()
    seen: list[tuple] = []
    original = fm.segment_cross_spectrum

    def _spy(seg_r, seg_m, eps=1e-6):
        seen.append((seg_r.shape, seg_m.shape))
        return original(seg_r, seg_m, eps)

    with mock.patch.object(fm, "segment_cross_spectrum", side_effect=_spy):
        with torch.no_grad():
            model(torch.randn(2, 100, 6), torch.randn(2, 50, 1280))

    assert seen[0] == ((2, 4, 8, 128), (2, 4, 8, 128))


if __name__ == "__main__":
    test_same_seed_a1_a2_a3_base_identical()
    test_a3_beta_zero_matches_a1_output()
    test_a3_beta_bounded()
    test_segment_fft_axis_is_eight_steps_not_four_segments()
    test_a3_forward_uses_segment_internal_fft()
    print("融合模型结构校验全部通过")
