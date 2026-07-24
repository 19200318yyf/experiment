# Probe 实验协议审计

## P0 / P1 / P2 定义

| Probe | 输入 | 分类器 |
|-------|------|--------|
| P0 | `mean(base, segment)`，A1 Gate 融合后特征 | Trial1 上拟合 LogisticRegression，Trial2 评估 |
| P1 | `mean(spectral, segment)`，跨谱分支特征 | 同上 |
| P2 | `concat(base, spectral)` | 同上 |

## 协议合规性

| 检查项 | 状态 |
|--------|------|
| 标准化仅用 Trial1 均值/方差 | ✓ |
| 未在 Val 上调超参（固定 C=1.0, max_iter=2000） | ✓ |
| Probe 分类器在 Trial1 训练、Trial2 评估 | ✓ |
| 未用 Val 选 checkpoint 后再在 Val 上评 probe | ✓ |

## 需注意的限制

1. **特征来源模型**：当前 probe 使用 `phase3_spectral_probe/pretrain/` 重新训练的 A3/A1 checkpoint，**不是** `phase3_diagnostic_v4` 的正式 run。因此 probe 内 `a1_fedavg_val_acc`（如 95%）与正式诊断 A1（~88%）不可直接对比。
2. **P0 vs A1 端到端**：P0=92% 是「冻结 A3 底座 + 线性 probe」的上界估计；A1 端到端是「MLP(128→64)+Dropout+联合训练」。二者任务不同，P0 更高**不必然**表示泄漏，更可能反映 **MLP 头过拟合/小样本不稳定**。
3. **P0 特征来自 A3 模型的 base**：与纯 A1 底座略有差异（A3 与 A1 共享 gate 结构但训练轨迹不同）。

## 结论（2026-06-13）

- P1≈77% >> 随机 9.09%：跨谱含类别信息
- P2 < P0（均值 −1.42%）：与 base **冗余**，concat 增维引入噪声
- 下一步：A1 分类头消融（A1 MLP vs A1L Linear），再考虑 A4 频域条件 Gate
