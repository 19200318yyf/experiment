"""Phase20-only model extension. No changes to legacy model dispatch."""
import types
import torch
from torch import nn
import fusion_models as legacy

ORIGINAL_BUILD = legacy.build_fusion_model
VARIANTS = ("A4SCG", "A4ECG")
RESIDUAL_SCALE = 0.1

def combine(self, base, residual):
    if self.variant == "A4ECG":
        inputs = torch.cat((base.mean(1, keepdim=True),
                            residual.mean(1, keepdim=True)), dim=-1)
    else:
        inputs = torch.cat((base, residual), dim=-1)
    gate = torch.sigmoid(self.stage_gate(inputs))
    return base + RESIDUAL_SCALE * gate * residual, gate

def forward(self, imu, camera, collect_stats=False, video_mask=None,
            permutation=None):
    video, inertial = self.encoder.encode(imu, camera)
    video = legacy.apply_video_feature_mask(video, video_mask)
    vp = legacy.segment_pool_features(video, self.num_segments)
    ip = legacy.segment_pool_features(inertial, self.num_segments)
    q = legacy.build_motion_cross_descriptor(
        imu, camera, self.num_segments, use_video_diff=self.use_video_diff,
        use_cross_spectrum=self.use_cross_spectrum,
        descriptor_mode=self.descriptor_mode, video_mask=video_mask,
        align_steps=self.align_steps, fft_length=self.spectral_fft_length,
        window=self.spectral_window, keep_dc=self.spectral_keep_dc)
    base = self.gate_core.a1_gate(vp, ip)
    residual = self.gate_core.spectral_proj(q.detach())
    if permutation is not None:
        residual = residual[:, permutation, :]
    fused, gate = combine(self, base, residual)
    logits = self.classifier(fused.mean(dim=1))
    if collect_stats:
        return logits, {"stage_gate_mean": float(gate.detach().mean()),
                        "stage_gate_std": float(gate.detach().std(unbiased=False))}
    return logits

def build_fusion_model(variant, num_classes, **kwargs):
    if variant not in VARIANTS:
        return ORIGINAL_BUILD(variant, num_classes, **kwargs)
    model = ORIGINAL_BUILD("A4PLR", num_classes, **kwargs)
    # Preserve common initialization and the subsequent minibatch RNG stream.
    with torch.random.fork_rng(devices=[]):
        model.stage_gate = nn.Sequential(nn.Linear(256, 32), nn.ReLU(),
                                         nn.Linear(32, 1))
    model.variant = variant
    model.forward = types.MethodType(forward, model)
    return model

def install():
    import revision.unified_runner as runner
    runner.run_unified_experiment.__globals__["build_fusion_model"] = build_fusion_model
    return runner
