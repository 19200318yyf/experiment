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
    build_motion_cross_descriptor,
    build_fusion_model,
    segment_cross_spectrum,
    segment_frequency_coherence,
    split_segments,
)
from spectral_config import (
    SPECTRAL_ALIGN_STEPS,
    SPECTRAL_DESCRIPTOR_DIM,
    SPECTRAL_NUM_SEGMENTS,
    SPECTRAL_RFFT_BINS,
    SPECTRAL_SEGMENT_LENGTH,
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


def test_canonical_motion_descriptor_dimensions():
    assert SPECTRAL_ALIGN_STEPS == 32
    assert SPECTRAL_NUM_SEGMENTS == 4
    assert SPECTRAL_SEGMENT_LENGTH == 8
    assert SPECTRAL_RFFT_BINS == 5
    assert SPECTRAL_DESCRIPTOR_DIM == 10
    q_cv = build_motion_cross_descriptor(
        torch.randn(2, 140, 6),
        torch.randn(2, 32, 1280),
    )
    assert q_cv.shape == (2, 4, 10)


def test_descriptor_ablation_modes_keep_shape_and_isolate_factors():
    e_imu = torch.randn(2, 32)
    e_video = torch.randn(2, 32)
    normalized = segment_frequency_coherence(
        e_imu, e_video, descriptor_mode="normalized_complex",
    )
    raw = segment_frequency_coherence(
        e_imu, e_video, descriptor_mode="unnormalized_complex",
    )
    real_only = segment_frequency_coherence(
        e_imu, e_video, descriptor_mode="normalized_real",
    )
    assert normalized.shape == raw.shape == (2, 4, 10)
    assert real_only.shape == (2, 4, 5)
    assert not torch.allclose(normalized, raw)
    assert torch.allclose(real_only, normalized[..., :5], atol=1e-6)


def test_descriptor_ablation_variants_use_plain_injection_and_fair_initialization():
    seed = 42
    models = {}
    for variant in ("A4PL", "A4PLU", "A4PLR"):
        set_seed(seed)
        models[variant] = build_fusion_model(variant, 11)
        assert models[variant].residual_mode == "plain"
    assert models["A4PL"].descriptor_mode == "normalized_complex"
    assert models["A4PLU"].descriptor_mode == "unnormalized_complex"
    assert models["A4PLR"].descriptor_mode == "normalized_real"
    assert models["A4PL"].spectral_descriptor_dim == 10
    assert models["A4PLR"].spectral_descriptor_dim == 5
    assert models["A4PLR"].gate_core.spectral_proj.in_features == 5
    for key in ("encoder.imu_conv.conv1.weight", "classifier.weight"):
        assert torch.equal(models["A4PL"].state_dict()[key], models["A4PLU"].state_dict()[key])
    assert torch.equal(
        models["A4PL"].state_dict()["encoder.imu_conv.conv1.weight"],
        models["A4PLR"].state_dict()["encoder.imu_conv.conv1.weight"],
    )
    assert torch.equal(
        models["A4PL"].state_dict()["gate_core.spectral_proj.weight"],
        models["A4PLU"].state_dict()["gate_core.spectral_proj.weight"],
    )


def test_a4ln_is_layernorm_direct_injection_without_beta():
    model = build_fusion_model("A4LN", 11)
    core = model.gate_core
    assert core.residual_mode == "layernorm_direct"
    assert core.raw_beta is None
    assert "gate_core.raw_beta" not in dict(model.named_parameters())

    h_v = torch.randn(2, 4, 128)
    h_i = torch.randn(2, 4, 128)
    q_cv = torch.randn(2, 4, 10)
    core.eval()
    with torch.no_grad():
        base = core.a1_gate(h_v, h_i)
        expected = base + core.spectral_norm(core.spectral_proj(q_cv))
        actual = core(h_v, h_i, q_cv)
    assert torch.allclose(actual, expected, atol=1e-6)


def test_a4_direct_variants_share_stochastic_initialization():
    seed = 42
    set_seed(seed)
    plain = build_fusion_model("A4PL", 11)
    set_seed(seed)
    normalized = build_fusion_model("A4LN", 11)
    set_seed(seed)
    controlled = build_fusion_model("A4L", 11)

    for key in ("encoder.imu_conv.conv1.weight", "gate_core.spectral_proj.weight", "classifier.weight"):
        assert torch.equal(plain.state_dict()[key], normalized.state_dict()[key])
        assert torch.equal(plain.state_dict()[key], controlled.state_dict()[key])


if __name__ == "__main__":
    test_same_seed_a1_a2_a3_base_identical()
    test_a3_beta_zero_matches_a1_output()
    test_a3_beta_bounded()
    test_segment_fft_axis_is_eight_steps_not_four_segments()
    test_a3_forward_uses_segment_internal_fft()
    test_canonical_motion_descriptor_dimensions()
    test_descriptor_ablation_modes_keep_shape_and_isolate_factors()
    test_descriptor_ablation_variants_use_plain_injection_and_fair_initialization()
    test_a4ln_is_layernorm_direct_injection_without_beta()
    test_a4_direct_variants_share_stochastic_initialization()
    print("融合模型结构校验全部通过")
