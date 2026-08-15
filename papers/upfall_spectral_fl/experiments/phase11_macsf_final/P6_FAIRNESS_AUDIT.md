# P6 公平性审计：Phase10 时域门控 vs Phase11 MACSF

审计日期：2026-08-13。结论：**不重训时域门控。**

## 对照对象

- 时域门控：Phase10 Adam-aligned `FedAvg + A1L`，目录 `experiments/phase10_reviewer_revision/runs_adam_aligned/`
- MACSF：Phase11 `FedAvg + A4PL`，目录 `experiments/phase11_macsf_final/runs/`

## 一致项

| 项目 | 双方设置 |
|---|---|
| 数据协议 | `protocol_dev_v2_fallpos`；严格未见受试者 `protocol_subject_heldout_strict_fold{0-4}_v1_fallpos` |
| 优化器 / 学习率 | Adam / `1e-3` |
| 轮次 / 本地 epoch / batch | 50 / 3 / 4 |
| 客户端 | 15 个客户端，每轮 12 个 |
| 分类头 | `linear` |
| E2 选模 | `eval_split=test`，使用第 50 轮参数，不用测试集挑检查点 |
| 种子 | 42–46 |

## 已知差异（不构成重训理由）

1. **E1 开发集选模指标**：Phase11 二分类用 Accuracy、11 类用 Macro-F1；Phase10 runner 默认 Accuracy。该差异只影响参与客户端检查点，不影响 E2 第 50 轮测试。
2. **检查点文件**：Phase11 同时保存 `model.pt` 与 `round50_checkpoint.pt`。Phase10 A1L 只有 `model.pt`。对 E2，该文件就是第 50 轮状态，可直接用于 E6。对 E1，A1L 的 `model.pt` 是 best-val，与 MACSF E6（优先 round50）不完全同检查点；E1 时域门控鲁棒性若报告需加脚注。
3. **方法结构**：A1L 为时域门控，A4PL 为运动对齐复交叉频谱注入；分类头同为线性层，但融合分支不同。这是方法差异，不是协议不公。

## 决定

- 条件性 30 次时域门控重训：**取消**。
- E6 时域门控推理：主做严格未见受试者 50 个 run；参与客户端不作主表。
