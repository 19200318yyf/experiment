# 无效实验批次：`invalid_aggregation_v1`

**日期**：2026-06-13  
**原因**：FedAvg/FedProx 使用累计分母计算权重（权重和≈3.1 而非 1.0）；仅聚合 `named_parameters()`，遗漏 BatchNorm buffer；final 无 Val 时误选第 1 轮为 best。  
**处置**：保留日志与 `result.json`，**不得进入论文表格**。

## 标记规则

| 阶段 | 算法 | 标记 |
|------|------|------|
| Phase0 | centralized | `engineering_smoke`（可作冒烟） |
| Phase0 | fedavg | `invalid_aggregation_v1` |
| Phase1A | centralized | 可用（无联邦聚合） |
| Phase1A | fedavg / fedprox | `invalid_aggregation_v1` |
| Phase1B | scaffold | `invalid_aggregation_v1` + 实现待复查 |
| Phase1B | proposed A3 fedavg | `invalid_aggregation_v1` |
| Phase3 | 全部 A0–A3 fedavg | `invalid_aggregation_v1` + 旧 A2/A3 结构问题 |

## 统计

共 **67** 次 run（`experiments/**/runs/*/result.json`）。

- Phase0：2（1 冒烟 + 1 无效联邦）
- Phase1A：48（centralized 可用；fedavg/fedprox 无效）
- Phase1B SCAFFOLD：3（无效）
- Phase1B A3：3（无效）
- Phase3：16（无效）

## Phase3 参考数值（仅供异常诊断，非正式结论）

| 变体 | Val best（dev, seed 42–44） | 备注 |
|------|----------------------------|------|
| A0 | 53.51% ± 7.78% | 聚合错误 |
| A1 | 60.98% ± 4.08% | 仅初步趋势，不能正式断言 |
| A2 | 35.98% ± 4.08% | 旧实现丢相位，机制可解释 |
| A3 | 56.86% ± 8.51% | 旧 FFT 位置/尺度问题 |

## 可继续使用

- `manifest/`、`data/`、`data/features/camera_mobilenet_v2/`
- Phase0 centralized 冒烟
- Phase1A centralized（未受聚合 bug 影响）

## 修复后训练器版本

`trainer_version: v2_correct_aggregation`（`fed_aggregate.fedavg_aggregate` + 完整 state_dict + final 保留最后一轮）

## 批量标记

```bash
python papers/upfall_spectral_fl/code/tools/stamp_invalid_runs.py
```
