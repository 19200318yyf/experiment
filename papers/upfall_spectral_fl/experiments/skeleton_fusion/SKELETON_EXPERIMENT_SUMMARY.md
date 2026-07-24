# IMU + Skeleton 骨架融合实验总结

> 实验轨道：`skeleton_fusion`（独立于 A/B 主 proposed 轨道）  
> 汇总日期：2026-06-18  
> 协议：`protocol_dev_v1`（Trial 1 训练 / Trial 2 验证）

---

## 1. 实验目的

验证 **Belt IMU + 离线骨架** 作为视觉辅助模态的可行性，并对比：

- 单模态基线（IMU / Skeleton）
- 普通融合（Late Concat）
- IMU 主导门控（`z = m + gate × s`）
- 频域一致性调节门控（用 IMU/骨架运动能量频谱调节 skeleton 贡献）

与 RGB MobileNet 路线不同，本轨道强调：**运动语义对齐、隐私友好、IMU 为主模态**。

---

## 2. 目录与隔离方式

| 类型 | 路径 |
|------|------|
| 代码模块 | `code/proposed/skeleton_experiments/` |
| 数据工具 | `code/tools/skeleton_io.py`, `extract_skeleton_features.py`, `build_skeleton_proposed_data.py` |
| 骨架特征 | `data/features/skeleton_mediapipe_pose_v1/` |
| 训练数据 | `data/protocol_*/proposed_skeleton/`（与 `proposed/` 并列，不覆盖） |
| 实验产物 | `experiments/skeleton_fusion/runs/` |
| 日志 | `experiments/skeleton_fusion/archive/` |

**未修改** `run.py`、`fusion_models.py`、`md_train.py` 及现有 RGB 实验数据。

---

## 3. 数据流水线（Step 1）

### 3.1 骨架提取

| 项 | 配置 |
|----|------|
| 视频来源 | UP-Fall Camera1 RGB 帧 |
| 提取器 | MediaPipe PoseLandmarker（Tasks API） |
| 模型 | `pose_landmarker_lite.task`（本地复制） |
| 试点范围 | **Trial 1 + Trial 2**，15 名被试 |
| 对齐帧数 | 32 帧/事件（均匀采样） |
| 关节数 | 33（x, y, confidence） |

### 3.2 预处理

1. 低置信度关节线性插值（阈值 0.3）
2. 以髋部中心为原点、肩宽尺度归一化
3. 计算一阶关节速度
4. 构造 6 维工程运动信号：`hip_speed`, `hip_vertical_speed`, `torso_angle`, `torso_angular_speed`, `body_scale_change`, `knee_ankle_speed`

### 3.3 数据质量统计

| 指标 | 数值 |
|------|------|
| 提取成功 | **325 / 329**（4 个检测失败） |
| 平均有效关节比例 | **73.0%** ± 30.5% |
| 平均插值帧比例 | 27.0% |
| 低质量事件（有效关节 < 50%） | 79 个（24.3%） |
| dev 协议覆盖率 | 98.8% |

### 3.4 训练/验证样本数（dev）

| Split | 样本数 |
|-------|--------|
| train | 164 |
| val | 161 |

IMU 形状：`[140, 6]`（Belt 加速度 + 角速度）  
Skeleton 形状：`[32, 33, 3]` + 工程信号 `[32, 6]`

---

## 4. 模型变体

| 变体 | 模态 | 融合方式 | 骨架缺失 MD |
|------|------|----------|------------|
| **S0IMU** | IMU | Conv1D → GRU → 分类 | 否 |
| **S1SK** | Skeleton | 关节 xy 展开 → Linear → GRU → 分类 | 否 |
| **S2CAT** | IMU + Skeleton | 双编码器，末端拼接 `[m; s]` | **是（p=0.3）** |
| **S3GATE** | IMU + Skeleton | IMU 主导：`z = m + σ(gate) × s` | **是（p=0.3）** |
| **S4FGATE** | IMU + Skeleton | S3 + 频域一致性 `q_freq` 调节 gate | **是（p=0.3）** |

### 编码器结构（与 A 系列对齐）

- **IMU 编码器**：Conv1D(6→128) → GRU(128) → LayerNorm → 对齐 32 步
- **Skeleton 编码器**：Linear(66→128) → GRU(128) → LayerNorm → 对齐 32 步
- **分段**：4 段 × 8 步，段内 mean pooling
- **分类头**：Linear（d_hid=128 → 11 类）

### S4FGATE 频域模块

比较 IMU 运动能量（加速度/角速度模长）与骨架工程信号运动能量的 **段内 rFFT 相干 + 相位差**（10 维），经 MLP 得到 `q_freq`，用于调节 skeleton 贡献：

```
z = m + g_time × q_freq × s
```

频域模块**不直接承担分类**，仅调节 skeleton 门控。

---

## 5. 训练配置（Step 2 + Step 3/4 统一）

| 参数 | 值 |
|------|-----|
| phase | `skeleton_fusion` |
| protocol | `dev` |
| task | multiclass（11 类） |
| algorithm | **FedAvg** |
| seeds | **42, 43, 44** |
| rounds | 50 |
| batch_size | 4 |
| local_epochs | 3 |
| learning_rate | 0.001 |
| clients_per_round | 12 |
| fedprox_mu | 0.01（配置项，FedAvg 未启用 prox） |
| modality_dropout_p | 0.3（S2/S3/S4）；S0/S1 为 0 |
| trainer_version | `v2_correct_aggregation` |
| model_version | `skeleton_imu_fusion_v1` |
| GPU | CUDA device 0 |

### 验证与选模

- **val_full**：骨架可用（mask=1.0）
- **val_missing**：骨架全缺失（mask=0.0）
- **val_mixed**：固定 30% 样本缺失骨架
- **selection_score** = 0.5×full + 0.3×mixed + 0.2×missing
- 保存 `best_model_full.pt`（按 full acc）与 `best_model_robust.pt`（按 robust score）

---

## 6. 实验执行记录

| 阶段 | 脚本 | 内容 | 状态 | 时间 |
|------|------|------|------|------|
| Step 1 | `step1_extract_skeleton.sh` | 骨架提取 + 质量统计 + 构建 pkl | ✅ 完成 | ~12 min |
| Step 2 | `step2_baselines.sh` | S0IMU / S1SK / S2CAT × 3 seeds | ✅ 完成 | ~8 min |
| Step 3/4 | `step3_4_gate.sh` | S3GATE / S4FGATE × 3 seeds | ✅ 完成 | ~19 min |

**总计：15 个 FedAvg run**（5 变体 × 3 seeds）

---

## 7. 实验结果

### 7.1 汇总表（3 seeds 均值 ± 标准差）

| 模型 | val_full ↑ | val_missing ↑ | val_mixed ↑ | robust score ↑ |
|------|-----------|--------------|------------|---------------|
| S0IMU | 77.85 ± 0.77% | 77.85 ± 0.77% | 77.85 ± 0.77% | 77.85 ± 0.77 |
| S1SK | 81.99 ± 0.88% | 9.32 ± 0.00% | 62.11 ± 1.52% | 61.49 ± 0.87 |
| **S2CAT** | **87.78 ± 0.77%** | 68.12 ± 4.87% | 81.78 ± 2.79% | **83.46 ± 1.20** |
| **S3GATE** | 87.37 ± 1.06% | 70.39 ± 4.55% | **82.61 ± 1.76%** | **83.60 ± 0.79** |
| S4FGATE | 87.16 ± 1.28% | 70.81 ± 4.84% | 82.40 ± 1.63% | 82.73 ± 1.63 |

### 7.2 各 run 明细（val_full / robust score）

| 变体 | seed=42 | seed=43 | seed=44 |
|------|---------|---------|---------|
| S0IMU | 78.88 / 78.88 | 77.02 / 77.02 | 77.64 / 77.64 |
| S1SK | 82.61 / 61.80 | 82.61 / 62.36 | 80.75 / 60.31 |
| S2CAT | 87.58 / 82.11 | **88.82 / 85.03** | 86.96 / 83.23 |
| S3GATE | 86.34 / 82.48 | **88.82 / 84.22** | 86.96 / 84.10 |
| S4FGATE | 85.71 / 80.50 | **88.82 / 84.35** | 86.96 / 83.35 |

### 7.3 相对增益（相对 S0IMU 基线）

| 对比 | full acc Δ | 说明 |
|------|-----------|------|
| S1SK vs S0IMU | **+4.1%** | 骨架单模态优于 IMU |
| S2CAT vs S0IMU | **+9.9%** | 多模态融合增益显著 |
| S2CAT vs S1SK | **+5.8%** | 融合 > 骨架单模态 |
| S3GATE vs S2CAT | -0.4% | 门控与拼接接近 |
| S4FGATE vs S3GATE | -0.2% | 频域模块暂未带来额外增益 |

---

## 8. 结论

### 8.1 骨架路线是否可行？

**可行。** 试点结果满足预设判断标准：

- ✅ Skeleton-only（82%）> IMU-only（78%）
- ✅ Late Concat（88%）明显高于二者
- ✅ 门控融合（S3GATE 87%）与拼接接近，且 robust score 略优

### 8.2 频域模块

S4FGATE 在 full acc 和 robust score 上**未超过** S3GATE / S2CAT。可能原因：

- Trial 1/2 试点数据上，IMU/骨架频域一致性信号区分度有限
- 低质量骨架事件占 24%，频域特征噪声较大
- `q_freq` 初始化或 engineered 信号选择需进一步调参

### 8.3 与 RGB 路线对比（参考）

| 路线 | dev val full（约） | 特点 |
|------|-------------------|------|
| RGB MobileNet + IMU（A1 系列） | ~92% | 含背景/外观信息，准确率更高 |
| **Skeleton + IMU（本轨道）** | **~88%** | 隐私友好、运动语义明确、可解释性更好 |

差距约 4 个百分点，符合「去掉 RGB 外观后信息减少」的预期。

### 8.4 部署侧含义

- **S3GATE** 是较合理的部署候选：IMU 为主，骨架缺失时退化为 IMU（missing ≈ 70%，远高于 S1SK 的 9%）
- 骨架仅在本地提取，联邦通信不传原始视频

---

## 9. 产物索引

```
experiments/skeleton_fusion/
├── runs/                          # 15 个 run（含 result.json, run_config.json, checkpoint）
├── archive/
│   ├── pilot_pipeline_*.log       # Step1+2 主流水线日志
│   └── step3_4_gate_*.log         # Step3/4 日志
└── SKELETON_EXPERIMENT_SUMMARY.md # 本文档

data/features/skeleton_mediapipe_pose_v1/
├── skeleton_features.pkl          # 325 事件骨架特征
├── quality_stats.json             # 质量统计
└── feature_spec.json

data/protocol_dev_v1/proposed_skeleton/
├── train.pkl                      # 164 样本
└── val.pkl                        # 161 样本
```

---

## 10. 后续建议

1. **扩展 Trial 3**：在 `protocol_final_v1` 上跑完整 train/test 评估
2. **频域调参**：针对 S4FGATE 调整 `q_freq` 初始化、engineered 信号子集、频带划分
3. **质量过滤**：对 `valid_ratio < 0.5` 的 79 个事件做 ablation，评估骨架质量对融合的上限
4. **与 RGB 正式对比表**：在同一 dev 协议下并列 IMU / Skeleton / IMU+Skeleton Gate / IMU+RGB Gate

---

## 附录：复现命令

```bash
# Step 1：骨架提取（已完成，可跳过）
bash experiments/skeleton_fusion/scripts/step1_extract_skeleton.sh

# Step 2：基线
bash experiments/skeleton_fusion/scripts/step2_baselines.sh

# Step 3/4：门控
bash experiments/skeleton_fusion/scripts/step3_4_gate.sh

# 单次训练示例
export PYTHONPATH="code/tools:code/proposed"
python code/proposed/skeleton_experiments/run_skeleton.py \
  --phase skeleton_fusion --protocol dev --variant S3GATE \
  --algorithm fedavg --seed 42 --rounds 50
```
