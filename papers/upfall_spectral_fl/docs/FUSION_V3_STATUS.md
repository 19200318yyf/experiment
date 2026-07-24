# 融合模型 v3 实现说明

## 当前状态（已实现，待重新诊断）

`code/proposed/fusion_models.py` **已是段内 8 步 FFT**，不是对 4 个 segment 均值做 FFT。

### A3-v3 实际数据流

```text
encode → [B,32,D]
split_segments → [B,4,8,D]
segment mean → [B,4,D]  （A1 gate 输入，与 A1 相同）
proj(r/m) → split → [B,4,8,D]
segment_cross_spectrum：沿 dim=2（8步）做 rFFT → [B,4,2D]
spectral_proj → [B,4,D]
z = gate_out + alpha * spectral
```

### 公平初始化

- `TemporalGateBase`：encoder + gate_core + classifier
- A1/A2/A3 先 `super().__init__()` 建底座，再追加频域层
- 测试：`code/tools/test_fusion_fair_init.py`

## 已跑批次说明

| 批次 | 目录 | 结构 | 结论 |
|------|------|------|------|
| Phase3 旧版 | `phase3_fusion_models/` | 错误聚合 + 旧 A2/A3 | `invalid_aggregation_v1` |
| A0/A1 诊断 | `phase3_diagnostic/` | v2 训练器 | 过关，可作对照 |
| A2/A3-v3 诊断 | `phase3_diagnostic_v3/` | v3 段内 FFT | **已跑完，A3 未过关** |

`phase3_diagnostic_v3` 是在 v3 代码下跑的，结构正确；结果可用于分析，但 A3 未达过关线，**不要进 final**。

## A3-v4（当前）

- `detach` 频域分支，不污染 SharedEncoder/Gate
- `beta = 0.1 * tanh(raw_beta)`，有界残差
- `spectral_norm` + RMS 对齐，`residual_ratio ≤ |beta|`
- `model_version: v4_detach_bounded_beta`

### D2 单种子结果（Centralized seed=42）

| 模型 | Val best | beta | residual_ratio | gate_mean |
|------|---------:|-----:|---------------:|----------:|
| A1 | 89.02% | — | — | （待补） |
| A3-v3 | 72.56% | 0.39 | 0.124 | 0.831 |
| **A3-v4** | **87.20%** | **0.060** | **0.060** | **0.815** |

D2 判定：相对 v3 大幅恢复；相对 A1 仍低 1.82%（边界）。未坍塌，beta 未顶格，残差比例正常。**可进入 6 次 FedAvg/Centralized 配对实验。**

```bash
# D2 已完成；下一步 6 runs（待用户确认后）
bash experiments/phase3_fusion_models/scripts/run_diagnostic_a3v4_6runs.sh
```
