"""Restore fusion_models from the last Phase14 bytecode."""
from pathlib import Path
import sys

_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))
from exec_pyc import exec_pyc

exec_pyc(__file__, globals())

# A4COS: replace 5-dim normalized cross-spectrum with per-segment cosine similarity.
import types

import torch.nn as _nn
import torch.nn.functional as _F

_ORIG_BUILD_FUSION_MODEL = build_fusion_model


def segment_cosine_descriptor(
    imu,
    camera,
    num_segments,
    *,
    use_video_diff=True,
    video_mask=None,
    align_steps=32,
    **_kwargs,
):
    e_imu = imu_motion_energy(imu)
    e_video = video_motion_energy(camera) if use_video_diff else video_static_energy(camera)
    if video_mask is not None:
        mask = video_mask.view(-1, 1).to(device=e_video.device, dtype=e_video.dtype)
        e_video = e_video * mask
    e_imu = align_to_steps(e_imu.unsqueeze(-1), align_steps).squeeze(-1)
    e_video = align_to_steps(e_video.unsqueeze(-1), align_steps).squeeze(-1)
    seg_i = split_segments(e_imu.unsqueeze(-1), num_segments).squeeze(-1)
    seg_v = split_segments(e_video.unsqueeze(-1), num_segments).squeeze(-1)
    cosine = (_F.normalize(seg_i, dim=-1, eps=1e-6) * _F.normalize(seg_v, dim=-1, eps=1e-6)).sum(dim=-1, keepdim=True)
    return cosine


def _cosine_forward(self, imu, camera, collect_stats=False, video_mask=None):
    r, m = self.encoder.encode(imu, camera)
    r = apply_video_feature_mask(r, video_mask)
    r_pool = segment_pool_features(r, self.num_segments)
    m_pool = segment_pool_features(m, self.num_segments)
    q_cv = segment_cosine_descriptor(
        imu,
        camera,
        self.num_segments,
        use_video_diff=self.use_video_diff,
        video_mask=video_mask,
        align_steps=self.align_steps,
    )
    if collect_stats:
        z, stats = self.gate_core(r_pool, m_pool, q_cv, collect_stats=True)
        stats["use_video_diff"] = float(self.use_video_diff)
        stats["descriptor"] = "cosine1d"
        return self.classifier(z.mean(dim=1)), stats
    z = self.gate_core(r_pool, m_pool, q_cv)
    return self.classifier(z.mean(dim=1))


def build_fusion_model(variant, num_classes, **kwargs):
    if variant == "A4COS":
        model = _ORIG_BUILD_FUSION_MODEL("A4PLR", num_classes, **kwargs)
        out_features = model.gate_core.spectral_proj.out_features
        model.gate_core.spectral_proj = _nn.Linear(1, out_features)
        model.spectral_descriptor_dim = 1
        model.descriptor_mode = "cosine1d"
        model.forward = types.MethodType(_cosine_forward, model)
        return model
    return _ORIG_BUILD_FUSION_MODEL(variant, num_classes, **kwargs)



# Phase20 A4SCG: segment-conditioned spectral residual gate.
_A4SCG_ORIG_BUILD = build_fusion_model

def _a4scg_forward(self, imu, camera, collect_stats=False, video_mask=None, _shuffle_segments=False):
    r, m = self.encoder.encode(imu, camera)
    r = apply_video_feature_mask(r, video_mask)
    r_pool = segment_pool_features(r, self.num_segments)
    m_pool = segment_pool_features(m, self.num_segments)
    q_cv = build_motion_cross_descriptor(
        imu,
        camera,
        self.num_segments,
        use_video_diff=self.use_video_diff,
        use_cross_spectrum=self.use_cross_spectrum,
        descriptor_mode=self.descriptor_mode,
        video_mask=video_mask,
        align_steps=self.align_steps,
        fft_length=self.spectral_fft_length,
        window=self.spectral_window,
        keep_dc=self.spectral_keep_dc,
    )
    base = self.gate_core.a1_gate(r_pool, m_pool)
    residual = self.gate_core.spectral_proj(q_cv)
    if _shuffle_segments:
        residual = residual.flip(dims=(1,))
    gate = torch.sigmoid(self.stage_gate(torch.cat([base, residual], dim=-1)))
    fused = base + 0.1 * gate * residual
    logits = self.classifier(fused.mean(dim=1))
    if collect_stats:
        return logits, {"descriptor": "normalized_real", "stage_gate_mean": float(gate.mean().detach().cpu()), "stage_gate_std": float(gate.std().detach().cpu())}
    return logits

def build_fusion_model(variant, num_classes, **kwargs):
    if variant == "A4SCG":
        model = _A4SCG_ORIG_BUILD("A4PLR", num_classes, **kwargs)
        model.stage_gate = _nn.Sequential(
            _nn.Linear(256, 32), _nn.ReLU(), _nn.Linear(32, 1)
        )
        model.variant = "A4SCG"
        model.forward = types.MethodType(_a4scg_forward, model)
        return model
    return _A4SCG_ORIG_BUILD(variant, num_classes, **kwargs)

