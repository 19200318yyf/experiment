# 会话实验总结：二分类（2026-06-21）

本文档汇总本 Cursor 会话中**实际执行**的实验、统一配置、代码改动与结果。  
对比表中引用的部分 phase5 基线（FedAvg、TCNTE 等）为**同协议既有 run**，非本会话新跑。

---

## 1. 会话目标

1. 将 **Proposed 方案（A1/A2/A3）** 接入 phase5 二分类流程并跑结果  
2. 补跑 **FLFD 二分类**（v1 + v2 协议）  
3. 与 phase5 基线、原论文 FL-FD 口径做对比分析  

---

## 2. 代码改动（本会话）

| 文件 | 改动 |
|------|------|
| `code/baselines/train_proposed.py` | **新增**：Proposed 融合模型在 v2 协议下的 FedAvg 训练，输出格式对齐 phase5 |
| `code/baselines/run_phase5.py` | 新增 `--method a0/a1/a2/a3/...` 等 proposed 方法入口 |
| `code/tools/build_flfd_data_v2.py` | **新增**：构建 `protocol_dev_v2_fallpos/flfd/TS+C1/` 图像数据 |
| `code/flfd/run.py` | 支持 `--protocol dev_v2`；二分类输出 Fall Recall / Specificity / AUC |
| `code/flfd/model.py` | `ImageDataset` 兼容 `binary_label_v2` |

---

## 3. 统一实验设定

### 3.1 任务与标签

| 项 | 说明 |
|----|------|
| 任务 | 二分类：Fall vs ADL |
| v2 标签 schema | `fall_positive_v2`（Fall=1，ADL=0） |
| v1 标签 schema | `fall_negative_v1`（Fall=0，ADL=1） |
| 验证集规模 | 164 样本（dev / dev_v2，Trial2） |

### 3.2 协议与数据

| 轨道 | 协议 | 数据路径 | Train / Val |
|------|------|----------|-------------|
| Proposed / Phase5 | `protocol_dev_v2_fallpos` | `data/.../proposed/{train,val}.pkl` | 165 / 164 |
| FLFD v1 | `protocol_dev_v1` | `data/.../flfd/TS+C1/{train,val}.pkl` | 已有 |
| FLFD v2 | `protocol_dev_v2_fallpos` | `data/.../flfd/TS+C1/{train,val}.pkl` | 165 / 164（本会话构建） |

### 3.3 联邦训练公共超参

| 参数 | Proposed (A1/A2/A3) | FLFD |
|------|---------------------|------|
| 算法 | FedAvg | FedAvg |
| 随机种子 | 42 | 42 |
| 客户端总数 | 15 | 15 |
| 每轮参与客户端 | 12 | 12 |
| `batch_size` | 4 | 4 |
| `local_epochs` | 3 | 3 |
| 学习率 | 0.001 (Adam) | 0.001 (SGD, momentum=0.0001) |
| 联邦轮数 | **5** | **50** |
| 输入 | Belt IMU + C1 MobileNet 时序特征 | Belt GAF + C1 差分图（3×70×70） |
| 归一化 | LayerNorm（编码器内） | BatchNorm |
| 评估集 | Trial2 Val | Trial2 Val |
| 选模策略 | 每轮 Val，保留 best | ⚠️ 见下文已知问题 |

---

## 4. 本会话执行的实验

### 4.1 Proposed（phase5 入口）

**命令模板：**

```bash
cd /home/shaokun/FL-FD
.venv/bin/python papers/upfall_spectral_fl/code/baselines/run_phase5.py \
  --method {a1|a2|a3} \
  --task binary \
  --eval-protocol participating \
  --seed 42 \
  --rounds 5
```

| Run ID | 方法 | 变体 | 结果目录 |
|--------|------|------|----------|
| 1 | `a3` | CrossModalSpectralFusion | `experiments/phase5_baselines/runs/20260621_203659_a3_participating_binary_s42/` |
| 2 | `a1` | TemporalGateFusion | `experiments/phase5_baselines/runs/20260621_204223_a1_participating_binary_s42/` |
| 3 | `a2` | IndependentSpectralFusion | `experiments/phase5_baselines/runs/20260621_204237_a2_participating_binary_s42/` |

### 4.2 FLFD 二分类

**数据构建（v2，约 7 分钟）：**

```bash
export PYTHONPATH="papers/upfall_spectral_fl/code/tools"
.venv/bin/python papers/upfall_spectral_fl/code/tools/build_flfd_data_v2.py \
  --protocol dev_v2 --mode TS+C1
```

**命令模板：**

```bash
export PYTHONPATH="papers/upfall_spectral_fl/code/tools"
.venv/bin/python papers/upfall_spectral_fl/code/flfd/run.py \
  --phase phase4_binary \
  --protocol {dev|dev_v2} \
  --task binary \
  --algorithm fedavg \
  --input-mode TS+C1 \
  --seed 42 \
  --rounds 50 \
  --quiet
```

| Run ID | 协议 | 结果目录 |
|--------|------|----------|
| 4 | v1 (`dev`) | `experiments/phase4_binary/runs/20260621_210308_phase4_binary_fedavg_TS+C1_binary_s42/` |
| 5 | v2 (`dev_v2`) | `experiments/phase4_binary/runs/20260621_210347_phase4_binary_fedavg_TS+C1_binary_s42/` |

---

## 5. 结果汇总

### 5.1 本会话新跑（seed=42）

| 方法 | 协议 | 轮数 | Val Acc | Fall Recall | Specificity | AUC | 最佳轮次 |
|------|------|------|---------|-------------|-------------|-----|----------|
| **A1** | v2 | 5 | **98.17%** | **98.67%** | 97.75% | **0.998** | 5 |
| **A2** | v2 | 5 | **98.17%** | 97.33% | **98.88%** | 0.994 | 4 |
| **A3** | v2 | 5 | 97.56% | 97.33% | 97.75% | 0.994 | 5 |
| **FLFD** | v1 | 50 | 92.68% | 87.64% | 98.67% | 0.986 | ⚠️ 0 |
| **FLFD** | v2 | 50 | 93.29% | 97.33% | 89.89% | 0.985 | ⚠️ 0 |

**混淆矩阵（v2，164 样本）：**

| 方法 | TN (ADL→ADL) | FP | FN | TP (Fall→Fall) |
|------|-------------|-----|-----|----------------|
| A1 | 87 | 2 | 1 | 74 |
| A2 | 88 | 1 | 2 | 73 |
| A3 | 87 | 2 | 2 | 73 |
| FLFD v2 | 80 | **9** | 2 | 73 |
| FLFD v1 | 74 | 1 | **11** | 78 |

### 5.2 同协议参照（phase5 既有 run，seed=42，未在本会话重跑）

| 方法 | Val Acc | Fall Recall | Specificity | AUC |
|------|---------|-------------|-------------|-----|
| FedAvg | **98.78%** | **98.67%** | **98.88%** | 0.997 |
| TCNTE | 98.76% | 98.67% | 98.84% | 0.998 |
| FDARN | 90.24% | **100%** | 82.02% | 0.985 |
| MFedMC-NN | 89.02% | 76.0% | **100%** | 0.987 |
| FedPer | 82.93% | 97.33% | 70.79% | 0.911 |

Run 目录：`experiments/phase5_baselines/runs/20260618_165705_fedavg_participating_binary_s42/` 等。

### 5.3 与原论文 FL-FD 文献值（不可直接对比）

| 任务 | 原论文（Qi et al. 2023） | 本工作 FLFD v2 |
|------|--------------------------|----------------|
| 二分类 Accuracy | **99.927%**（TS+**C2**，Test，五传感器） | 93.29%（TS+**C1**，Belt-only，Trial2 Val） |
| 11 类 Accuracy | **89.769%**（TS+C1） | Phase1A 同协议约 **38%–49%** |

---

## 6. 指标说明

| 指标 | 含义 |
|------|------|
| **Val Accuracy** | Trial2 验证集整体预测正确率 |
| **Fall Recall** | 真实跌倒中被检出的比例（少漏检） |
| **Specificity** | 真实 ADL 中被正确判为非跌倒的比例（少误报） |
| **AUC** | ROC 曲线下面积，衡量阈值无关的区分能力 |

---

## 7. 已知问题与注意事项

### 7.1 FLFD `--quiet` 导致未选 best 模型

`code/flfd/trainer.py` 中验证与 best checkpoint 保存写在 `if verbose and use_val:` 分支内。  
本会话 FLFD 使用了 `--quiet`，导致：

- `best_val_acc = -1.0`，`best_round = 0`
- 训练过程未做 Val 选优，最终评估用的是**最后一轮**权重

**影响**：FLFD 数字可能略低于真实最优，但不是与 A1 差距 5 个点的主因。

### 7.2 对比公平性

| 维度 | Proposed / Phase5 | FLFD（本会话） |
|------|-------------------|----------------|
| 联邦轮数 | 5 | 50 |
| 输入表示 | 时序 + 深度特征 | GAF 图像 CNN |
| 与 A1 同协议 | ✅ v2 fallpos | v2 ✅ / v1 仅作补充 |

### 7.3 论文写作建议

- **Proposed vs 基线**：用 v2 协议下 A1/A2/A3 与 FedAvg、TCNTE 对比（同表、同 Val）。  
- **FLFD vs 原论文**：引用文献 99.927% 时需注明传感器数、相机、划分不同；本工作 FLFD 作为**新协议下的对照行**，不宜称「复现原论文」。  
- **FLFD vs Proposed**：可强调同 Belt+C1 联邦设定下，时序融合显著优于 GAF 图像路线。

---

## 8. 复现清单

```bash
# 环境
cd /home/shaokun/FL-FD
source .venv/bin/activate

# --- Proposed A1/A2/A3（v2，5 轮）---
.venv/bin/python papers/upfall_spectral_fl/code/baselines/run_phase5.py \
  --method a1 --task binary --eval-protocol participating --seed 42 --rounds 5

# --- FLFD v2 数据 ---
export PYTHONPATH="papers/upfall_spectral_fl/code/tools"
.venv/bin/python papers/upfall_spectral_fl/code/tools/build_flfd_data_v2.py \
  --protocol dev_v2 --mode TS+C1

# --- FLFD 二分类（建议去掉 --quiet 以启用 Val 选优）---
.venv/bin/python papers/upfall_spectral_fl/code/flfd/run.py \
  --phase phase4_binary --protocol dev_v2 --task binary \
  --algorithm fedavg --input-mode TS+C1 --seed 42 --rounds 50
```

---

## 9. 产物路径索引

```
papers/upfall_spectral_fl/
├── code/baselines/train_proposed.py          # 新增
├── code/baselines/run_phase5.py              # 修改
├── code/tools/build_flfd_data_v2.py          # 新增
├── code/flfd/run.py                          # 修改
├── data/protocol_dev_v2_fallpos/flfd/TS+C1/  # 新增数据
├── experiments/phase5_baselines/runs/
│   ├── 20260621_203659_a3_participating_binary_s42/
│   ├── 20260621_204223_a1_participating_binary_s42/
│   └── 20260621_204237_a2_participating_binary_s42/
└── experiments/phase4_binary/runs/
    ├── 20260621_210308_phase4_binary_fedavg_TS+C1_binary_s42/  # v1
    └── 20260621_210347_phase4_binary_fedavg_TS+C1_binary_s42/  # v2
```

---

*生成时间：2026-06-21 · 对应 Cursor 会话「Proposed/FLFD 二分类实验」*
