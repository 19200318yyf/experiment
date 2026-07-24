# A4L（MACS-Gate v2）实现要点

> 源文件：`code/proposed/fusion_models.py`

## 论文公式对照摘要

| 符号 | 代码实现 | 说明 |
|------|----------|------|
| **q_cv** | `build_motion_cross_descriptor` → `segment_frequency_coherence` | IMU/视频运动能量序列分段 rFFT，相干+相位差 → `[B,N,10]` |
| **A1 基座** | `A1GateCore(primary="video")` | `z_base = h_v + σ(W·[h_v,h_i,h_v⊙h_i,|h_v−h_i|]) · h_i` |
| **RMSAlign** | `spectral * (base_rms / spec_rms)` | 将 `Proj(LN(q_cv.detach()))` 的 RMS 对齐到 A1 输出 RMS |
| **β** | `raw_beta=0` 初始化，`β = 0.1·tanh(raw_beta)` | **零初始化、有界**（最大 0.1）；非硬 clip 参数 |
| **输出** | `z = z_base + β · spectral_aligned` | 训练初期 ≈ A1L，频域残差渐进启用 |

## q_cv 构造：运动能量与段内频域相干

```python
def build_motion_cross_descriptor(
    imu: torch.Tensor,
    camera: torch.Tensor,
    num_segments: int = 4,
    *,
    use_video_diff: bool = True,
    use_cross_spectrum: bool = True,
    video_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """IMU 运动能量 + 视频运动变化 → 跨模态频域一致性描述 q_cv → [B,N,10]。"""
    e_imu = imu_motion_energy(imu)
    e_video = video_motion_energy(camera) if use_video_diff else video_static_energy(camera)
    if video_mask is not None:
        mask = video_mask.view(-1, 1).to(device=e_video.device, dtype=e_video.dtype)
        e_video = e_video * mask
    if not use_cross_spectrum:
        b = e_imu.shape[0]
        return torch.zeros(b, num_segments, 10, device=imu.device, dtype=imu.dtype)
    return segment_frequency_coherence(e_imu, e_video, num_segments)


```

## q_cv 底层：segment_frequency_coherence

```python
def segment_frequency_coherence(
    e_a: torch.Tensor, e_b: torch.Tensor, num_segments: int = 4, eps: float = 1e-6
) -> torch.Tensor:
    """段内 rFFT 相干 + 相位差，保留 5 个频率 bin → [B,N,10]。"""
    e_a = align_to_steps(e_a.unsqueeze(-1), 32).squeeze(-1)
    e_b = align_to_steps(e_b.unsqueeze(-1), 32).squeeze(-1)
    seg_a = split_segments(e_a.unsqueeze(-1), num_segments).squeeze(-1)
    seg_b = split_segments(e_b.unsqueeze(-1), num_segments).squeeze(-1)
    fa = torch.fft.rfft(seg_a.float(), dim=2)
    fb = torch.fft.rfft(seg_b.float(), dim=2)
    cross = fa * fb.conj()
    coherence = (torch.abs(cross) / (torch.abs(fa) * torch.abs(fb) + eps)).real
    phase_diff = torch.angle(cross)
    return torch.cat([coherence, phase_diff], dim=-1).to(dtype=e_a.dtype)


```

## RMSAlign 与 β：MACSResidualGateCore（A4L 核心）

```python
class MACSResidualGateCore(nn.Module):
    """A4-v2：z = A1_gate + β·RMSAlign(Proj(q_cv))；运动跨谱 q_cv detach，β 零初始化。"""

    FREQ_DIM = 10
    BETA_MAX = 0.1

    def __init__(self, d_hid: int = 128, use_high_order: bool = True):
        super().__init__()
        self.use_high_order = use_high_order
        self.a1_gate = A1GateCore(d_hid, primary="video")
        self.spectral_proj = nn.Linear(self.FREQ_DIM, d_hid)
        self.spectral_norm = nn.LayerNorm(d_hid)
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

    def bounded_beta(self) -> torch.Tensor:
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

        spectral = self.spectral_norm(self.spectral_proj(q_cv.detach()))
        base_rms = base.detach().pow(2).mean(dim=-1, keepdim=True).sqrt()
        spec_rms = spectral.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
        spectral = spectral * (base_rms / spec_rms)
        beta = self.bounded_beta()
        out = base + beta * spectral

        if not collect_stats:
            return out
        spec_norm = (beta * spectral).norm(dim=-1).mean().item()
        base_norm = base.norm(dim=-1).mean().item()
        stats = {
            **gate_stats,
            "gate_mode": "residual",
            "beta": beta.item(),
            "raw_beta": self.raw_beta.item(),
            "residual_ratio": spec_norm / max(base_norm, 1e-6),
            "q_cv_norm": q_cv.norm(dim=-1).mean().item(),
        }
        return out, stats


```

## A4L 前向：MotionAlignedCrossModalSpectralGateFusion

```python
class MotionAlignedCrossModalSpectralGateFusion(nn.Module):
    """A4 MACS-Gate v2：运动对齐跨模态频域 + A1 残差式高阶融合。"""

    def __init__(
        self,
        num_classes: int,
        d_hid: int = 128,
        num_segments: int = 4,
        align_steps: int = 32,
        head_type: str = "mlp",
        use_video_diff: bool = True,
        use_cross_spectrum: bool = True,
        use_high_order: bool = True,
        gate_mode: str = "residual",
    ):
        super().__init__()
        self.num_segments = num_segments
        self.align_steps = align_steps
        self.d_hid = d_hid
        self.use_video_diff = use_video_diff
        self.use_cross_spectrum = use_cross_spectrum
        self.use_high_order = use_high_order
        self.gate_mode = gate_mode
        self.encoder = SharedEncoder(d_hid, align_steps)
        if gate_mode == "replace":
            self.gate_core = MACSHighOrderGateCore(d_hid)
        else:
            self.gate_core = MACSResidualGateCore(d_hid, use_high_order=use_high_order)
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
            video_mask=video_mask,
        )

        if collect_stats:
            z, stats = self.gate_core(r_pool, m_pool, q_cv, collect_stats=True)
            stats["use_video_diff"] = float(self.use_video_diff)
            stats["use_cross_spectrum"] = float(self.use_cross_spectrum)
            return self.classifier(z.mean(dim=1)), stats
        z = self.gate_core(r_pool, m_pool, q_cv)
        return self.classifier(z.mean(dim=1))


```

## 工厂：build_fusion_model 中 A4L 分支

```python
    if variant == "A4L":
        return MotionAlignedCrossModalSpectralGateFusion(
            num_classes, head_type="linear", **_a4_ablation_flags("A4"),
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
            num_classes, **_a4_ablation_flags(variant),
        )
    if variant not in variants:
        raise ValueError(f"未知融合变体: {variant}")
    return variants[variant](num_classes)
```
