"""Proposed 轨道：A0–A3 融合模型（v3：段内 8 步 FFT + 共享 TemporalGate 底座）。

频域路径（A2/A3）统一为：
  [B,32,D] → split_segments → [B,4,8,D] → 沿 dim=2（每段 8 步）做 rFFT → [B,4,D] 残差

注意：绝不在 segment_pool [B,4,D] 上直接做 FFT（那样只有 3 个频率 bin）。
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectral_config import (
    SPECTRAL_ALIGN_STEPS,
    SPECTRAL_DESCRIPTOR_DIM,
    SPECTRAL_NUM_SEGMENTS,
)


class Conv1dEncoder(nn.Module):
    def __init__(self, input_dim: int, n_filters: int = 32, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, n_filters, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(n_filters, n_filters * 2, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(n_filters * 2, n_filters * 4, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pooling = nn.MaxPool1d(kernel_size=2, stride=2)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float().permute(0, 2, 1)
        x = self.dropout(self.pooling(self.relu(self.conv1(x))))
        x = self.dropout(self.pooling(self.relu(self.conv2(x))))
        x = self.dropout(self.pooling(self.relu(self.conv3(x))))
        return x.permute(0, 2, 1)


def align_to_steps(x: torch.Tensor, target_steps: int = SPECTRAL_ALIGN_STEPS) -> torch.Tensor:
    if x.shape[1] == target_steps:
        return x
    x = x.permute(0, 2, 1)
    x = F.interpolate(x, size=target_steps, mode="linear", align_corners=False)
    return x.permute(0, 2, 1)


def split_segments(x: torch.Tensor, num_segments: int = SPECTRAL_NUM_SEGMENTS) -> torch.Tensor:
    """[B,T,D] → [B,N,L,D]，要求 T 可被 N 整除。"""
    b, t, d = x.shape
    assert t % num_segments == 0, f"T={t} 无法均分为 {num_segments} 段"
    seg_len = t // num_segments
    return x.reshape(b, num_segments, seg_len, d)


def segment_pool_features(x: torch.Tensor, num_segments: int) -> torch.Tensor:
    """与 split + mean 等价，保留供 A0/A1 路径使用。"""
    return split_segments(x, num_segments).mean(dim=2)


def segment_spectral_magnitude(x_seg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """每段沿 L=8 步做 rFFT，幅值归一化后沿频率维聚合 → [B,N,D]。"""
    x_f = torch.fft.rfft(x_seg.float(), dim=2)
    mag = torch.abs(x_f)
    mag = mag / mag.amax(dim=2, keepdim=True).clamp(min=eps)
    return mag.mean(dim=2).to(dtype=x_seg.dtype)


def segment_cross_spectrum(r_seg: torch.Tensor, m_seg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """段内 8 步归一化跨谱，实/虚部沿频率聚合 → [B,N,2D]。"""
    r_f = torch.fft.rfft(r_seg.float(), dim=2)
    m_f = torch.fft.rfft(m_seg.float(), dim=2)
    cross = r_f * m_f.conj()
    cross = cross / (torch.abs(r_f) * torch.abs(m_f) + eps)
    real = cross.real.mean(dim=2)
    imag = cross.imag.mean(dim=2)
    return torch.cat([real, imag], dim=-1)


def imu_motion_energy(imu: torch.Tensor, gyro_weight: float = 1.0) -> torch.Tensor:
    """IMU 运动强度：||acc|| + λ||gyro|| → [B,T]。"""
    acc = imu[..., :3].float()
    gyro = imu[..., 3:6].float()
    return acc.norm(dim=-1) + gyro_weight * gyro.norm(dim=-1)


def video_motion_energy(camera: torch.Tensor) -> torch.Tensor:
    """视频帧间变化强度 → [B,T]。"""
    cam = camera.float()
    diff = cam[:, 1:] - cam[:, :-1]
    e = diff.norm(dim=-1)
    e = F.pad(e, (1, 0), value=0.0)
    return e


def segment_frequency_coherence(
    e_a: torch.Tensor,
    e_b: torch.Tensor,
    num_segments: int = SPECTRAL_NUM_SEGMENTS,
    eps: float = 1e-6,
    descriptor_mode: str = "normalized_complex",
    align_steps: int = SPECTRAL_ALIGN_STEPS,
    fft_length: int | None = None,
    window: str = "rectangular",
    keep_dc: bool = True,
) -> torch.Tensor:
    """段内交叉频谱描述。

    默认输出 [B,N,10]（5 个频率 bin 的实部+虚部）。
    `normalized_real` 只返回实部，默认 [B,N,5]。
    """
    valid_modes = {"normalized_complex", "unnormalized_complex", "normalized_real"}
    if descriptor_mode not in valid_modes:
        raise ValueError(f"未知交叉频谱描述模式: {descriptor_mode}")
    if align_steps % num_segments != 0:
        raise ValueError("align_steps must be divisible by num_segments")
    segment_length = align_steps // num_segments
    fft_length = segment_length if fft_length is None else int(fft_length)
    if fft_length < segment_length:
        raise ValueError("fft_length must not truncate a segment")
    if window not in {"rectangular", "hann", "hamming"}:
        raise ValueError(f"unknown spectral window: {window}")
    e_a = align_to_steps(e_a.unsqueeze(-1), align_steps).squeeze(-1)
    e_b = align_to_steps(e_b.unsqueeze(-1), align_steps).squeeze(-1)
    seg_a = split_segments(e_a.unsqueeze(-1), num_segments).squeeze(-1)
    seg_b = split_segments(e_b.unsqueeze(-1), num_segments).squeeze(-1)
    if window == "hann":
        window_values = torch.hann_window(
            segment_length, periodic=False, device=seg_a.device, dtype=torch.float32,
        )
    elif window == "hamming":
        window_values = torch.hamming_window(
            segment_length, periodic=False, device=seg_a.device, dtype=torch.float32,
        )
    else:
        window_values = torch.ones(segment_length, device=seg_a.device, dtype=torch.float32)
    seg_a_windowed = seg_a.float() * window_values.view(1, 1, -1)
    seg_b_windowed = seg_b.float() * window_values.view(1, 1, -1)
    fa = torch.fft.rfft(seg_a_windowed, n=fft_length, dim=2)
    fb = torch.fft.rfft(seg_b_windowed, n=fft_length, dim=2)
    if not keep_dc:
        # Removing the DC component changes the descriptor dimensionality.  Do
        # not merely zero it in place: the Phase11 sensitivity experiment must
        # measure the corresponding projection-input change explicitly.
        fa = fa[..., 1:]
        fb = fb[..., 1:]
    cross = fa * fb.conj()
    if descriptor_mode == "unnormalized_complex":
        descriptor = cross
    else:
        norm_a = fa.abs().pow(2).sum(dim=2, keepdim=True).sqrt()
        norm_b = fb.abs().pow(2).sum(dim=2, keepdim=True).sqrt()
        descriptor = cross / (norm_a * norm_b + eps)
    if descriptor_mode == "normalized_real":
        return descriptor.real.to(dtype=e_a.dtype)
    return torch.cat([descriptor.real, descriptor.imag], dim=-1).to(dtype=e_a.dtype)


def video_static_energy(camera: torch.Tensor) -> torch.Tensor:
    """视频帧静态强度（消融：不用帧间差分）→ [B,T]。"""
    return camera.float().norm(dim=-1)


def build_motion_cross_descriptor(
    imu: torch.Tensor,
    camera: torch.Tensor,
    num_segments: int = SPECTRAL_NUM_SEGMENTS,
    *,
    use_video_diff: bool = True,
    use_cross_spectrum: bool = True,
    descriptor_mode: str = "normalized_complex",
    video_mask: torch.Tensor | None = None,
    align_steps: int = SPECTRAL_ALIGN_STEPS,
    fft_length: int | None = None,
    window: str = "rectangular",
    keep_dc: bool = True,
) -> torch.Tensor:
    """IMU 运动能量 + 视频运动变化 → 跨模态频域一致性描述 q_cv → [B,N,10]。"""
    e_imu = imu_motion_energy(imu)
    e_video = video_motion_energy(camera) if use_video_diff else video_static_energy(camera)
    if video_mask is not None:
        mask = video_mask.view(-1, 1).to(device=e_video.device, dtype=e_video.dtype)
        e_video = e_video * mask
    if not use_cross_spectrum:
        b = e_imu.shape[0]
        segment_length = align_steps // num_segments
        n_fft = segment_length if fft_length is None else fft_length
        frequency_bins = n_fft // 2 + 1 - (0 if keep_dc else 1)
        descriptor_dim = frequency_bins if descriptor_mode == "normalized_real" else 2 * frequency_bins
        return torch.zeros(b, num_segments, descriptor_dim, device=imu.device, dtype=imu.dtype)
    return segment_frequency_coherence(
        e_imu,
        e_video,
        num_segments,
        descriptor_mode=descriptor_mode,
        align_steps=align_steps,
        fft_length=fft_length,
        window=window,
        keep_dc=keep_dc,
    )


def _segment_rfft_magnitude(e_seg: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """段内运动序列 rFFT 幅值，沿频率维归一化 → [B,N,F]。"""
    mag = torch.abs(torch.fft.rfft(e_seg.float(), dim=2))
    return mag / mag.sum(dim=2, keepdim=True).clamp(min=eps)


def _band_energy_ratios(mag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """低/中/高频能量占比 → 各 [B,N]。"""
    n = mag.shape[-1]
    t1 = max(1, n // 3)
    t2 = max(t1 + 1, (2 * n) // 3)
    low = mag[..., :t1].sum(dim=-1)
    mid = mag[..., t1:t2].sum(dim=-1)
    high = mag[..., t2:].sum(dim=-1)
    total = (low + mid + high).clamp(min=1e-6)
    return low / total, mid / total, high / total


def _spectral_centroid(mag: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    freqs = torch.arange(mag.shape[-1], device=mag.device, dtype=mag.dtype)
    return (mag * freqs).sum(dim=-1) / mag.sum(dim=-1).clamp(min=eps)


def _spectral_entropy(mag: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = mag / mag.sum(dim=-1, keepdim=True).clamp(min=eps)
    return -(p * (p + eps).log()).sum(dim=-1)


def _motion_energy_spectral_stats(
    e: torch.Tensor, num_segments: int = SPECTRAL_NUM_SEGMENTS,
) -> dict[str, torch.Tensor]:
    """单模态运动强度序列的段内局部频谱统计。"""
    e = align_to_steps(e.unsqueeze(-1), SPECTRAL_ALIGN_STEPS).squeeze(-1)
    seg = split_segments(e.unsqueeze(-1), num_segments).squeeze(-1)
    mag = _segment_rfft_magnitude(seg)
    low, mid, high = _band_energy_ratios(mag)
    return {
        "mag": mag.to(dtype=e.dtype),
        "low": low.to(dtype=e.dtype),
        "mid": mid.to(dtype=e.dtype),
        "high": high.to(dtype=e.dtype),
        "centroid": _spectral_centroid(mag).to(dtype=e.dtype),
        "entropy": _spectral_entropy(mag).to(dtype=e.dtype),
        "motion_mean": seg.mean(dim=2).to(dtype=e.dtype),
    }


def build_freq_reliability_features(
    imu: torch.Tensor,
    camera: torch.Tensor,
    num_segments: int = SPECTRAL_NUM_SEGMENTS,
    video_mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """IMU/视频局部运动频谱 + 跨模态频带差/相关 → [B,N,F]。

    video_mask=0 时视频运动能量置零，避免频域分支绕过缺失 Mask。
    """
    e_imu = imu_motion_energy(imu)
    e_video = video_motion_energy(camera)
    if video_mask is not None:
        e_video = e_video * video_mask.view(-1, 1).to(device=e_video.device, dtype=e_video.dtype)
    fi = _motion_energy_spectral_stats(e_imu, num_segments)
    fv = _motion_energy_spectral_stats(e_video, num_segments)
    band_diff = (fi["mag"] - fv["mag"]).abs()
    a = fi["mag"] - fi["mag"].mean(dim=-1, keepdim=True)
    b = fv["mag"] - fv["mag"].mean(dim=-1, keepdim=True)
    corr = (a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp(min=eps)
    return torch.cat([
        fi["mag"],
        fi["low"].unsqueeze(-1),
        fi["mid"].unsqueeze(-1),
        fi["high"].unsqueeze(-1),
        fi["centroid"].unsqueeze(-1),
        fi["entropy"].unsqueeze(-1),
        fv["mag"],
        fv["low"].unsqueeze(-1),
        fv["mid"].unsqueeze(-1),
        fv["high"].unsqueeze(-1),
        fv["centroid"].unsqueeze(-1),
        fv["entropy"].unsqueeze(-1),
        fv["motion_mean"].unsqueeze(-1),
        band_diff,
        corr.unsqueeze(-1),
    ], dim=-1)


class FreqReliabilityMLP(nn.Module):
    """频域可靠性门控 q_freq；bias 正初始化使初始≈1。"""

    def __init__(self, in_dim: int, d_hid: int = 128, init_bias: float = 2.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )
        nn.init.constant_(self.net[-1].bias, init_bias)

    def forward(self, freq_feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(freq_feat))


class IMUPrimaryFreqReliabilityFusion(nn.Module):
    """A4-I-L：IMU 主导时域门控 + 局部运动频谱可靠性调节视频贡献。

    Z = M + g_time × q_freq × R
    """

    FREQ_FEAT_DIM = 27  # 5+3+2 + 5+3+2+1 + 5+1

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "linear",
    ):
        super().__init__()
        self.num_segments = num_segments
        self.align_steps = align_steps
        self.d_hid = d_hid
        self.encoder = SharedEncoder(d_hid, align_steps)
        self.time_gate = nn.Sequential(
            nn.Linear(d_hid * 4, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )
        self.freq_reliability = FreqReliabilityMLP(self.FREQ_FEAT_DIM, d_hid)
        if head_type == "linear":
            self.classifier = nn.Linear(d_hid, num_classes)
        elif head_type == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(d_hid, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, num_classes),
            )
        else:
            raise ValueError(f"未知分类头类型: {head_type}")

    def _fuse(
        self,
        r: torch.Tensor,
        m: torch.Tensor,
        imu: torch.Tensor,
        camera: torch.Tensor,
        video_mask: torch.Tensor | None = None,
        collect_stats: bool = False,
    ):
        r_seg = split_segments(r, self.num_segments)
        m_seg = split_segments(m, self.num_segments)
        r_pool = r_seg.mean(dim=2)
        m_pool = m_seg.mean(dim=2)
        x = torch.cat([r_pool, m_pool, r_pool * m_pool, torch.abs(r_pool - m_pool)], dim=-1)
        g_time = torch.sigmoid(self.time_gate(x))
        freq_feat = build_freq_reliability_features(
            imu, camera, self.num_segments, video_mask=video_mask
        )
        q_raw = self.freq_reliability(freq_feat)
        if video_mask is None:
            availability = torch.ones(r.shape[0], 1, 1, device=r.device, dtype=r.dtype)
        else:
            availability = video_mask.view(-1, 1, 1).to(device=r.device, dtype=r.dtype)
        q_freq = q_raw * availability
        z = m_pool + g_time * q_freq * r_pool
        if not collect_stats:
            return z
        return z, {
            "fusion_primary": "imu",
            "gate_mean": g_time.mean().item(),
            "gate_std": g_time.std().item(),
            "q_freq_raw_mean": q_raw.mean().item(),
            "q_freq_mean": q_freq.mean().item(),
            "q_freq_std": q_freq.std().item(),
            "q_freq_min": q_freq.min().item(),
            "q_freq_max": q_freq.max().item(),
            "video_availability_mean": availability.mean().item(),
        }

    def forward(
        self,
        imu,
        camera,
        collect_stats: bool = False,
        video_mask: torch.Tensor | None = None,
    ):
        r, m = self.encoder.encode(imu, camera)
        r = apply_video_feature_mask(r, video_mask)
        if collect_stats:
            z, stats = self._fuse(r, m, imu, camera, video_mask=video_mask, collect_stats=True)
            return self.classifier(z.mean(dim=1)), stats
        z = self._fuse(r, m, imu, camera, video_mask=video_mask)
        return self.classifier(z.mean(dim=1))


def apply_video_feature_mask(r: torch.Tensor, video_mask: torch.Tensor | None) -> torch.Tensor:
    """在视频编码特征上施加样本级可用性掩码；video_mask=None 时不变。"""
    if video_mask is None:
        return r
    return r * video_mask.view(-1, 1, 1).to(dtype=r.dtype, device=r.device)


class SharedEncoder(nn.Module):
    def __init__(
        self, d_hid: int = 128, align_steps: int = SPECTRAL_ALIGN_STEPS,
        n_filters: int = 32,
    ):
        super().__init__()
        self.align_steps = align_steps
        self.imu_conv = Conv1dEncoder(6, n_filters)
        self.imu_rnn = nn.GRU(n_filters * 4, d_hid, batch_first=True)
        self.video_proj = nn.Linear(1280, d_hid)
        self.video_rnn = nn.GRU(d_hid, d_hid, batch_first=True)
        self.imu_norm = nn.LayerNorm(d_hid)
        self.video_norm = nn.LayerNorm(d_hid)

    def encode(self, imu: torch.Tensor, camera: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m_seq, _ = self.imu_rnn(self.imu_conv(imu))
        m = align_to_steps(self.imu_norm(m_seq), self.align_steps)
        r_seq, _ = self.video_rnn(self.video_proj(camera.float()))
        r = align_to_steps(self.video_norm(r_seq), self.align_steps)
        return r, m


class A1GateCore(nn.Module):
    """分段门控核心。

    primary="video" → z = r + gate × m（A1-V，视频主导）
    primary="imu"   → z = m + gate × r（A1-I，IMU 主导）
    """

    def __init__(self, d_hid: int = 128, primary: str = "video"):
        super().__init__()
        if primary not in ("video", "imu"):
            raise ValueError(f"未知主模态: {primary}")
        self.primary = primary
        self.gate = nn.Sequential(
            nn.Linear(d_hid * 4, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )

    def forward(
        self, r: torch.Tensor, m: torch.Tensor, collect_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        x = torch.cat([r, m, r * m, torch.abs(r - m)], dim=-1)
        gate = torch.sigmoid(self.gate(x))
        if self.primary == "video":
            out = r + gate * m
        else:
            out = m + gate * r
        if not collect_stats:
            return out
        stats = {
            "fusion_primary": self.primary,
            "gate_mean": gate.mean().item(),
            "gate_std": gate.std().item(),
            "gate_min": gate.min().item(),
            "gate_max": gate.max().item(),
            "gate_lt_01_ratio": (gate < 0.1).float().mean().item(),
            "gate_gt_09_ratio": (gate > 0.9).float().mean().item(),
        }
        return out, stats


class A4GateCore(nn.Module):
    """旧版频域条件 Gate（A4FC 消融）：g = sigmoid(g_base_logits + γ·Δg_freq)。"""

    FREQ_FEAT_DIM = 10
    GAMMA_MAX = 0.1

    def __init__(self, d_hid: int = 128):
        super().__init__()
        self.gate_logits = nn.Sequential(
            nn.Linear(d_hid * 4, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )
        self.freq_gate = nn.Sequential(
            nn.Linear(self.FREQ_FEAT_DIM, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )
        self.raw_gamma = nn.Parameter(torch.tensor(0.0))

    def bounded_gamma(self) -> torch.Tensor:
        return self.GAMMA_MAX * torch.tanh(self.raw_gamma)

    def forward(
        self,
        r: torch.Tensor,
        m: torch.Tensor,
        freq_feat: torch.Tensor,
        collect_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        x = torch.cat([r, m, r * m, torch.abs(r - m)], dim=-1)
        g_logits = self.gate_logits(x)
        dg = self.freq_gate(freq_feat)
        gamma = self.bounded_gamma()
        gate = torch.sigmoid(g_logits + gamma * dg)
        out = r + gate * m
        if not collect_stats:
            return out
        stats = {
            "gate_mean": gate.mean().item(),
            "gate_std": gate.std().item(),
            "gate_min": gate.min().item(),
            "gate_max": gate.max().item(),
            "gate_lt_01_ratio": (gate < 0.1).float().mean().item(),
            "gate_gt_09_ratio": (gate > 0.9).float().mean().item(),
            "gamma": gamma.item(),
            "raw_gamma": self.raw_gamma.item(),
            "freq_gate_norm": dg.norm(dim=-1).mean().item(),
        }
        return out, stats


class MACSHighOrderGateCore(nn.Module):
    """A4HO：高阶门控替换 A1（v1 探索版，易被 A4 残差版取代）。"""

    FREQ_DIM = 10

    def __init__(self, d_hid: int = 128):
        super().__init__()
        self.w_v = nn.Linear(d_hid, d_hid)
        self.w_i = nn.Linear(d_hid, d_hid)
        self.w_q = nn.Linear(self.FREQ_DIM, d_hid)
        self.gate_mlp = nn.Sequential(
            nn.Linear(d_hid, d_hid),
            nn.ReLU(),
            nn.Linear(d_hid, d_hid),
        )
        nn.init.zeros_(self.w_q.weight)
        nn.init.zeros_(self.w_q.bias)

    def forward(
        self,
        h_v: torch.Tensor,
        h_i: torch.Tensor,
        q_cv: torch.Tensor,
        collect_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        interact = self.w_v(h_v) * self.w_i(h_i) * self.w_q(q_cv)
        gate = torch.sigmoid(self.gate_mlp(interact))
        out = h_v + gate * h_i
        if not collect_stats:
            return out
        stats = {
            "fusion_primary": "video",
            "gate_mode": "replace",
            "gate_mean": gate.mean().item(),
            "gate_std": gate.std().item(),
            "q_cv_norm": q_cv.norm(dim=-1).mean().item(),
            "interact_norm": interact.norm(dim=-1).mean().item(),
        }
        return out, stats


class MACSResidualGateCore(nn.Module):
    """A4-v2 frequency residual with controlled and direct-injection variants."""

    FREQ_DIM = SPECTRAL_DESCRIPTOR_DIM
    BETA_MAX = 0.1

    def __init__(
        self,
        d_hid: int = 128,
        use_high_order: bool = True,
        residual_mode: str = "full",
        freq_dim: int = SPECTRAL_DESCRIPTOR_DIM,
    ):
        super().__init__()
        if residual_mode not in ("full", "plain", "layernorm_direct", "no_rms"):
            raise ValueError(f"未知 residual_mode: {residual_mode}")
        self.use_high_order = use_high_order
        self.residual_mode = residual_mode
        self.a1_gate = A1GateCore(d_hid, primary="video")
        self.spectral_proj = nn.Linear(freq_dim, d_hid)
        # MACSF (the plain/direct mode) deliberately has no post-projection
        # normalization and no learnable residual coefficient.  Keep these
        # parameters out of the module entirely so parameter counts reflect the
        # published computation graph.
        self.spectral_norm = None if residual_mode == "plain" else nn.LayerNorm(d_hid)
        if residual_mode in ("plain", "layernorm_direct"):
            self.register_parameter("raw_beta", None)
        else:
            self.raw_beta = nn.Parameter(torch.tensor(0.0))

    def bounded_beta(self) -> torch.Tensor:
        if self.raw_beta is None:
            return self.spectral_proj.weight.new_zeros(())
        return self.BETA_MAX * torch.tanh(self.raw_beta)

    def forward(
        self,
        h_v: torch.Tensor,
        h_i: torch.Tensor,
        q_cv: torch.Tensor,
        collect_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        if collect_stats:
            base, gate_stats = self.a1_gate(h_v, h_i, collect_stats=True)
        else:
            base = self.a1_gate(h_v, h_i)
            gate_stats = {}

        if not self.use_high_order:
            if collect_stats:
                gate_stats["gate_mode"] = "a1_only"
                return base, gate_stats
            return base

        q_det = q_cv.detach()
        if self.residual_mode == "plain":
            spectral = self.spectral_proj(q_det)
            out = base + spectral
            if not collect_stats:
                return out
            residual = spectral
        elif self.residual_mode == "layernorm_direct":
            spectral = self.spectral_norm(self.spectral_proj(q_det))
            out = base + spectral
            if not collect_stats:
                return out
            residual = spectral
        else:
            if self.spectral_norm is None:
                raise RuntimeError("controlled residual mode requires spectral_norm")
            spectral = self.spectral_norm(self.spectral_proj(q_det))
            beta = self.bounded_beta()
            if self.residual_mode == "no_rms":
                out = base + beta * spectral
                if not collect_stats:
                    return out
                residual = beta * spectral
            else:
                base_rms = base.detach().pow(2).mean(dim=-1, keepdim=True).sqrt()
                spec_rms = spectral.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
                spectral = spectral * (base_rms / spec_rms)
                out = base + beta * spectral
                if not collect_stats:
                    return out
                residual = beta * spectral

        spec_norm = residual.norm(dim=-1).mean().item()
        base_norm = base.norm(dim=-1).mean().item()
        stats = {
            **gate_stats,
            "gate_mode": self.residual_mode,
            "beta": self.bounded_beta().item()
            if self.residual_mode not in ("plain", "layernorm_direct") else 0.0,
            "raw_beta": self.raw_beta.item() if self.raw_beta is not None else 0.0,
            "residual_ratio": spec_norm / max(base_norm, 1e-6),
            "q_cv_norm": q_cv.norm(dim=-1).mean().item(),
        }
        return out, stats


class TemporalGateBase(nn.Module):
    """A1/A2/A3 共享底座：encoder + gate + classifier。"""

    BASE_PREFIXES = ("encoder.", "gate_core.", "classifier.")

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
        primary: str = "video",
    ):
        super().__init__()
        self.num_segments = num_segments
        self.align_steps = align_steps
        self.d_hid = d_hid
        self.head_type = head_type
        self.fusion_primary = primary
        self.encoder = SharedEncoder(d_hid, align_steps)
        self.gate_core = A1GateCore(d_hid, primary=primary)
        if head_type == "linear":
            self.classifier = nn.Linear(d_hid, num_classes)
        elif head_type == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(d_hid, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, num_classes),
            )
        else:
            raise ValueError(f"未知分类头类型: {head_type}")

    def encode_segments(
        self,
        imu: torch.Tensor,
        camera: torch.Tensor,
        video_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r, m = self.encoder.encode(imu, camera)
        r = apply_video_feature_mask(r, video_mask)
        r_seg = split_segments(r, self.num_segments)
        m_seg = split_segments(m, self.num_segments)
        r_pool = r_seg.mean(dim=2)
        m_pool = m_seg.mean(dim=2)
        return r_seg, m_seg, r_pool, m_pool

    def forward_gate(
        self, r_pool: torch.Tensor, m_pool: torch.Tensor, collect_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        return self.gate_core(r_pool, m_pool, collect_stats=collect_stats)

    def classify(self, z: torch.Tensor) -> torch.Tensor:
        return self.classifier(z.mean(dim=1))

    @classmethod
    def base_state_dict(cls, model: nn.Module) -> dict[str, torch.Tensor]:
        return {k: v.clone() for k, v in model.state_dict().items() if k.startswith(cls.BASE_PREFIXES)}


class LateConcatFusion(nn.Module):
    """A0 / A0L：末端拼接。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
    ):
        super().__init__()
        self.encoder = SharedEncoder(d_hid, align_steps)
        if head_type == "linear":
            self.classifier = nn.Linear(d_hid * 2, num_classes)
        elif head_type == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(d_hid * 2, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, num_classes),
            )
        else:
            raise ValueError(f"未知分类头类型: {head_type}")

    def forward(self, imu, camera, collect_stats: bool = False, video_mask: torch.Tensor | None = None):
        r, m = self.encoder.encode(imu, camera)
        r = apply_video_feature_mask(r, video_mask)
        return self.classifier(torch.cat([r.mean(1), m.mean(1)], dim=-1))


def _build_classifier(num_classes: int, d_hid: int, head_type: str) -> nn.Module:
    if head_type == "linear":
        return nn.Linear(d_hid, num_classes)
    if head_type == "mlp":
        return nn.Sequential(
            nn.Linear(d_hid, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, num_classes),
        )
    raise ValueError(f"未知分类头类型: {head_type}")


class IMUOnlyFusion(nn.Module):
    """M0：仅 Belt IMU，与 A1 共享分类头结构。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
        n_filters: int = 32,
    ):
        super().__init__()
        self.num_segments = num_segments
        self.align_steps = align_steps
        self.imu_conv = Conv1dEncoder(6, n_filters)
        self.imu_rnn = nn.GRU(n_filters * 4, d_hid, batch_first=True)
        self.imu_norm = nn.LayerNorm(d_hid)
        self.classifier = _build_classifier(num_classes, d_hid, head_type)

    def forward(self, imu, camera, collect_stats: bool = False, video_mask: torch.Tensor | None = None):
        m_seq, _ = self.imu_rnn(self.imu_conv(imu))
        m = align_to_steps(self.imu_norm(m_seq), self.align_steps)
        m_pool = segment_pool_features(m, self.num_segments)
        return self.classifier(m_pool.mean(dim=1))


class VideoOnlyFusion(nn.Module):
    """M1：仅 Camera1 视频，与 A1 共享分类头结构。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
    ):
        super().__init__()
        self.num_segments = num_segments
        self.align_steps = align_steps
        self.video_proj = nn.Linear(1280, d_hid)
        self.video_rnn = nn.GRU(d_hid, d_hid, batch_first=True)
        self.video_norm = nn.LayerNorm(d_hid)
        self.classifier = _build_classifier(num_classes, d_hid, head_type)

    def forward(self, imu, camera, collect_stats: bool = False, video_mask: torch.Tensor | None = None):
        r_seq, _ = self.video_rnn(self.video_proj(camera.float()))
        r = align_to_steps(self.video_norm(r_seq), self.align_steps)
        r = apply_video_feature_mask(r, video_mask)
        r_pool = segment_pool_features(r, self.num_segments)
        return self.classifier(r_pool.mean(dim=1))


class TemporalGateFusion(TemporalGateBase):
    """A1-V / A1-I：分段门控；primary=video 为视频主导，primary=imu 为 IMU 主导。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
        primary: str = "video",
    ):
        super().__init__(num_classes, d_hid, num_segments, align_steps, head_type=head_type, primary=primary)

    def forward(self, imu, camera, collect_stats: bool = False, video_mask: torch.Tensor | None = None):
        _, _, r_pool, m_pool = self.encode_segments(imu, camera, video_mask=video_mask)
        if collect_stats:
            z, gate_stats = self.forward_gate(r_pool, m_pool, collect_stats=True)
            return self.classify(z), gate_stats
        z = self.forward_gate(r_pool, m_pool)
        return self.classify(z)


class IndependentSpectralFusion(TemporalGateBase):
    """A2-v3：段内 8 步 FFT 幅值残差 + 零初始化 alpha。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
    ):
        super().__init__(num_classes, d_hid, num_segments, align_steps, head_type=head_type)
        self.alpha_r = nn.Parameter(torch.tensor(0.0))
        self.alpha_m = nn.Parameter(torch.tensor(0.0))

    def forward(self, imu, camera, collect_stats: bool = False, video_mask: torch.Tensor | None = None):
        r_seg, m_seg, r_pool, m_pool = self.encode_segments(imu, camera, video_mask=video_mask)
        r_mag = segment_spectral_magnitude(r_seg)
        m_mag = segment_spectral_magnitude(m_seg)
        r_in = r_pool + self.alpha_r * r_mag
        m_in = m_pool + self.alpha_m * m_mag

        gate_stats: dict[str, Any] = {}
        if collect_stats:
            z, gate_stats = self.forward_gate(r_in, m_in, collect_stats=True)
            base = z
        else:
            z = self.forward_gate(r_in, m_in)
            base = z

        stats = self._spectral_stats(base, r_mag, m_mag) if collect_stats else {}
        if collect_stats:
            stats.update(gate_stats)
            return self.classify(z), stats
        return self.classify(z)

    def _spectral_stats(self, base: torch.Tensor, r_mag: torch.Tensor, m_mag: torch.Tensor) -> dict[str, float]:
        r_res = self.alpha_r * r_mag
        m_res = self.alpha_m * m_mag
        base_norm = base.norm(dim=-1).mean().item()
        r_spec_norm = r_res.norm(dim=-1).mean().item()
        m_spec_norm = m_res.norm(dim=-1).mean().item()
        return {
            "base_norm": base_norm,
            "spectral_r_norm": r_spec_norm,
            "spectral_m_norm": m_spec_norm,
            "alpha_r": self.alpha_r.item(),
            "alpha_m": self.alpha_m.item(),
            "residual_ratio_r": r_spec_norm / max(base_norm, 1e-6),
            "residual_ratio_m": m_spec_norm / max(base_norm, 1e-6),
        }


class CrossModalSpectralFusion(TemporalGateBase):
    """A3-v4：段内跨谱残差，detach 编码器 + 有界 beta + 尺度对齐。

    频域分支不反向污染 SharedEncoder/Gate；beta ∈ [-0.1, 0.1]。
    """

    BETA_MAX = 0.1

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
    ):
        super().__init__(num_classes, d_hid, num_segments, align_steps, head_type=head_type)
        self.proj_r = nn.Linear(d_hid, d_hid)
        self.proj_m = nn.Linear(d_hid, d_hid)
        self.spectral_proj = nn.Linear(d_hid * 2, d_hid)
        self.spectral_norm = nn.LayerNorm(d_hid)
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

    def bounded_beta(self) -> torch.Tensor:
        return self.BETA_MAX * torch.tanh(self.raw_beta)

    def _compute_fusion_tensors(self, r: torch.Tensor, m: torch.Tensor):
        """返回 gate 后 base 与 RMS 对齐后的 spectral。"""
        r_seg = split_segments(r, self.num_segments)
        m_seg = split_segments(m, self.num_segments)
        r_pool = r_seg.mean(dim=2)
        m_pool = m_seg.mean(dim=2)
        base = self.forward_gate(r_pool, m_pool)

        r_spec = split_segments(self.proj_r(r.detach()), self.num_segments)
        m_spec = split_segments(self.proj_m(m.detach()), self.num_segments)
        cross_feat = segment_cross_spectrum(r_spec, m_spec)
        spectral = self.spectral_norm(self.spectral_proj(cross_feat))
        base_rms = base.detach().pow(2).mean(dim=-1, keepdim=True).sqrt()
        spec_rms = spectral.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        spectral = spectral * (base_rms / spec_rms)
        return base, spectral, r_pool, m_pool

    def extract_probe_features(self, imu, camera) -> tuple[torch.Tensor, torch.Tensor]:
        r, m = self.encoder.encode(imu, camera)
        base, spectral, _, _ = self._compute_fusion_tensors(r, m)
        return base.mean(dim=1), spectral.mean(dim=1)

    def forward(self, imu, camera, collect_stats: bool = False, video_mask: torch.Tensor | None = None):
        r, m = self.encoder.encode(imu, camera)
        r = apply_video_feature_mask(r, video_mask)
        base, spectral, r_pool, m_pool = self._compute_fusion_tensors(r, m)
        beta = self.bounded_beta()
        z = base + beta * spectral

        if collect_stats:
            _, gate_stats = self.forward_gate(r_pool, m_pool, collect_stats=True)
            stats = self._spectral_stats(base, spectral, beta)
            stats.update(gate_stats)
            return self.classify(z), stats
        return self.classify(z)

    def _spectral_stats(self, base: torch.Tensor, spectral: torch.Tensor, beta: torch.Tensor) -> dict[str, float]:
        base_norm = base.norm(dim=-1).mean().item()
        spec_norm = spectral.norm(dim=-1).mean().item()
        beta_val = beta.item()
        beta_spec_norm = (beta * spectral).norm(dim=-1).mean().item()
        return {
            "base_norm": base_norm,
            "spectral_norm": spec_norm,
            "beta_spectral_norm": beta_spec_norm,
            "raw_beta": self.raw_beta.item(),
            "beta": beta_val,
            "residual_ratio": beta_spec_norm / max(base_norm, 1e-6),
        }


class MotionAlignedCrossModalSpectralGateFusion(nn.Module):
    """A4 MACS-Gate v2：运动对齐跨模态频域 + A1 残差式高阶融合。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
        use_video_diff: bool = True,
        use_cross_spectrum: bool = True,
        use_high_order: bool = True,
        gate_mode: str = "residual",
        residual_mode: str = "full",
        descriptor_mode: str = "normalized_complex",
        spectral_fft_length: int | None = None,
        spectral_window: str = "rectangular",
        spectral_keep_dc: bool = True,
    ):
        super().__init__()
        self.num_segments = num_segments
        self.align_steps = align_steps
        self.d_hid = d_hid
        self.use_video_diff = use_video_diff
        self.use_cross_spectrum = use_cross_spectrum
        self.use_high_order = use_high_order
        self.gate_mode = gate_mode
        self.residual_mode = residual_mode
        self.descriptor_mode = descriptor_mode
        segment_length = align_steps // num_segments
        self.spectral_fft_length = segment_length if spectral_fft_length is None else int(spectral_fft_length)
        if self.spectral_fft_length < segment_length:
            raise ValueError("spectral_fft_length must not truncate a segment")
        self.spectral_window = spectral_window
        self.spectral_keep_dc = bool(spectral_keep_dc)
        frequency_bins = self.spectral_fft_length // 2 + 1
        if not spectral_keep_dc:
            frequency_bins -= 1
        if frequency_bins < 1:
            raise ValueError("spectral_keep_dc=False leaves no frequency bins")
        self.spectral_num_frequency_bins = frequency_bins
        self.spectral_descriptor_dim = (
            frequency_bins if descriptor_mode == "normalized_real" else 2 * frequency_bins
        )
        self.encoder = SharedEncoder(d_hid, align_steps)
        if gate_mode == "replace":
            self.gate_core = MACSHighOrderGateCore(d_hid)
        else:
            self.gate_core = MACSResidualGateCore(
                d_hid,
                use_high_order=use_high_order,
                residual_mode=residual_mode,
                freq_dim=self.spectral_descriptor_dim,
            )
        if head_type == "linear":
            self.classifier = nn.Linear(d_hid, num_classes)
        elif head_type == "mlp":
            self.classifier = nn.Sequential(
                nn.Linear(d_hid, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, num_classes),
            )
        else:
            raise ValueError(f"未知分类头类型: {head_type}")

    def forward(
        self,
        imu,
        camera,
        collect_stats: bool = False,
        video_mask: torch.Tensor | None = None,
    ):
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

        if collect_stats:
            z, stats = self.gate_core(r_pool, m_pool, q_cv, collect_stats=True)
            stats["use_video_diff"] = float(self.use_video_diff)
            stats["use_cross_spectrum"] = float(self.use_cross_spectrum)
            return self.classifier(z.mean(dim=1)), stats
        z = self.gate_core(r_pool, m_pool, q_cv)
        return self.classifier(z.mean(dim=1))


class FrequencyConditionedGateFusion(nn.Module):
    """A4FC：旧版频域条件 Gate（消融对照）。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = SPECTRAL_NUM_SEGMENTS,
        align_steps: int = SPECTRAL_ALIGN_STEPS,
        head_type: str = "mlp",
    ):
        super().__init__()
        self.num_segments = num_segments
        self.align_steps = align_steps
        self.d_hid = d_hid
        self.descriptor_mode = "normalized_complex"
        self.residual_mode = "frequency_conditioned_gate"
        self.encoder = SharedEncoder(d_hid, align_steps)
        self.gate_core = A4GateCore(d_hid)
        if head_type == "linear":
            self.classifier = nn.Linear(d_hid, num_classes)
        else:
            self.classifier = nn.Sequential(
                nn.Linear(d_hid, 64),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(64, num_classes),
            )

    def forward(self, imu, camera, collect_stats: bool = False, video_mask: torch.Tensor | None = None):
        r, m = self.encoder.encode(imu, camera)
        r = apply_video_feature_mask(r, video_mask)
        r_pool = segment_pool_features(r, self.num_segments)
        m_pool = segment_pool_features(m, self.num_segments)
        q_cv = build_motion_cross_descriptor(
            imu, camera, self.num_segments, video_mask=video_mask,
        )

        if collect_stats:
            z, stats = self.gate_core(r_pool, m_pool, q_cv, collect_stats=True)
            return self.classifier(z.mean(dim=1)), stats
        z = self.gate_core(r_pool, m_pool, q_cv)
        return self.classifier(z.mean(dim=1))


def _a4_ablation_flags(variant: str) -> dict[str, bool | str]:
    """A4 消融变体标志。"""
    flags: dict[str, bool | str] = {
        "use_video_diff": True,
        "use_cross_spectrum": True,
        "use_high_order": True,
        "gate_mode": "residual",
    }
    if variant == "A4ND":
        flags["use_video_diff"] = False
    elif variant == "A4NC":
        flags["use_cross_spectrum"] = False
    elif variant == "A4NH":
        flags["use_high_order"] = False
    elif variant == "A4HO":
        flags["gate_mode"] = "replace"
    return flags


def build_fusion_model(
    variant: str,
    num_classes: int,
    spectral_options: dict[str, Any] | None = None,
) -> nn.Module:
    spectral_options = dict(spectral_options or {})
    variant = {
        "A0LMD": "A0L", "A1LMD": "A1L", "A1LIMD": "A1LI", "A4ILMD": "A4IL",
    }.get(variant, variant)
    if variant == "A4IL":
        return IMUPrimaryFreqReliabilityFusion(num_classes, head_type="linear")
    linear_gate = {
        "A1L": ("linear", "video"),
        "A1LI": ("linear", "imu"),
    }
    if variant in linear_gate:
        head_type, primary = linear_gate[variant]
        return TemporalGateFusion(num_classes, head_type=head_type, primary=primary)
    linear_single = {
        "IMUL": IMUOnlyFusion,
        "VIDEOL": VideoOnlyFusion,
        "A0L": LateConcatFusion,
    }
    if variant in linear_single:
        return linear_single[variant](num_classes, head_type="linear")
    linear_spectral = {
        "A2L": IndependentSpectralFusion,
        "A3L": CrossModalSpectralFusion,
    }
    if variant in linear_spectral:
        return linear_spectral[variant](num_classes, head_type="linear")
    if variant == "A4L":
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, head_type="linear",
            **_a4_ablation_flags("A4"), residual_mode="full", **spectral_options,
        )
    if variant == "A4PL":
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, head_type="linear",
            **_a4_ablation_flags("A4"), residual_mode="plain", **spectral_options,
        )
    if variant == "A4PLU":
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, head_type="linear",
            **_a4_ablation_flags("A4"), residual_mode="plain",
            descriptor_mode="unnormalized_complex", **spectral_options,
        )
    if variant == "A4PLR":
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, head_type="linear",
            **_a4_ablation_flags("A4"), residual_mode="plain",
            descriptor_mode="normalized_real", **spectral_options,
        )
    if variant == "A4LN":
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, head_type="linear",
            **_a4_ablation_flags("A4"), residual_mode="layernorm_direct", **spectral_options,
        )
    if variant == "A4NR":
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, head_type="linear",
            **_a4_ablation_flags("A4"), residual_mode="no_rms", **spectral_options,
        )
    if variant == "A1I":
        return TemporalGateFusion(num_classes, primary="imu")
    if variant in ("A1", "A1V"):
        return TemporalGateFusion(num_classes, primary="video")
    variants = {
        "A0": LateConcatFusion,
        "IMU": IMUOnlyFusion,
        "VIDEO": VideoOnlyFusion,
        "A2": IndependentSpectralFusion,
        "A3": CrossModalSpectralFusion,
        "A4FC": FrequencyConditionedGateFusion,
    }
    if variant in ("A4", "A4ND", "A4NC", "A4NH", "A4HO"):
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, **_a4_ablation_flags(variant), **spectral_options,
        )
    if variant not in variants:
        raise ValueError(f"未知融合变体: {variant}")
    return variants[variant](num_classes)
