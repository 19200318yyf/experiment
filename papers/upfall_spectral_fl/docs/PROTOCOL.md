# UP-Fall 实验协议（upfall_spectral_fl v3）

## 1. 工作区隔离

- 根目录：`/home/shaokun/FL-FD/papers/upfall_spectral_fl/`
- 仅共享：`/home/shaokun/FL-FD/dataset/`（只读）
- manifest、data、code、experiments 均在本工作区内，不跨论文共用

## 2. 样本口径：Belt-only

主实验每事件 **1 个样本**（Belt IMU + Camera1）。五位置 FL-FD 复现单独实验，不进主表。

| 协议 | 每客户端 Train | 每客户端 Val |
|------|---------------|-------------|
| dev | 11（11类×Trial1） | 11（Trial2） |
| final | 22（Trial1+2） | — |

## 3. 双协议

### protocol_dev_v1

| Trial | 角色 |
|-------|------|
| 1 | Train |
| 2 | Val（选轮次、超参） |
| 3 | **完全隐藏**（不加载、不评分类指标） |

### protocol_final_v1

| Trial | 角色 |
|-------|------|
| 1+2 | Train（固定轮数，不早停） |
| 3 | Test（每配置最终评一次） |

## 4. 历史基线

76%–78% 为旧协议（五位置、Trial1+2、Batch=32）历史结果，**非本协议预设基线**。

## 5. 训练超参

- 默认 Batch size：**4**（开发阶段扫描 4/8）
- 默认 Local epochs：**3**（开发阶段扫描 3/5）
- FL-FD 归一化：**BatchNorm**
- Proposed 系：**LayerNorm/GroupNorm**（编码器内 LayerNorm）

## 6. IMU–视频 32 步对齐

```
IMU: Belt [140,6] → Conv1D → GRU → 线性插值 → [32, D]
Video: 均匀采样 32 帧 RGB → 冻结 MobileNetV2 → [32, 1280] → GRU → [32, D]
对齐: IMU 位置 i ↔ 视频帧 i，i=1..32
Segment: 32 步对齐后均分 4 段，每段 8 步
FFT: 每个 segment 内部执行 rFFT，得到 5 个频点
IMU 不足 140：末尾零填充
视频不足 32 帧：repeat 末帧
```

## 7. MobileNet 特征规范

| 项 | 值 |
|----|-----|
| torchvision | 运行环境记录于 `feature_spec.json` |
| 权重 | `MobileNet_V2_Weights.IMAGENET1K_V1` |
| Resize / Crop | 256 / 224 |
| 归一化 | ImageNet mean/std |
| 模式 | `model.eval()`，backbone 冻结 |
| 输出 | GAP 后 1280 维/帧 |
| 存储 | `event_id` 一一对应 |
| 版本 | `FEATURE_SPEC_VERSION` + git commit |

## 8. 对比层级

| 比较 | 结论范围 |
|------|---------|
| FL-FD vs Proposed | 完整系统优劣 |
| A0→A3 | 融合模块创新性（同编码器、同对齐） |

## 9. 主表

- **表1**：融合方法 × Centralized + FedAvg
- **表2**：FL-FD + Proposed × FedAvg + FedProx + SCAFFOLD


## 11. phase5 标签 v2 与 B0/B1 协议（fall_positive_v2）

| Schema | 跌倒 | ADL | 目录 |
|--------|------|-----|------|
| fall_negative_v1 | 0 | 1 | `protocol_*_v1`（只读保留） |
| fall_positive_v2 | 1 | 0 | `protocol_*_v2_fallpos` |

### 协议 A（参与客户端）

- dev：`protocol_dev_v2_fallpos`（T1 train / T2 val）
- final：`protocol_final_v2_fallpos`（T1+2 train / T3 test）

### 协议 B0（零样本）

- 目录：`protocol_heldout_b0_fold{k}_v2_fallpos`
- 12 人训练，3 人测试，禁止用测试受试者数据更新参数

### 协议 B1（新客户端个性化）

- 目录：`protocol_heldout_b1_fold{k}_v2_fallpos`
- T1 adapt / T2 仅记录曲线 / T3 测试
- 统一适配预算：`adapt_epochs=10`, `adapt_lr=1e-4`, Head-only 主表

5 折划分见 `manifest/subject_folds_v1.json`。

## 12. 统一实验协议（UPU v1）

自 phase7 起，所有**新主表实验**按 **`docs/UNIFIED_PROTOCOL.md`** 执行：

- 数据：`protocol_dev_v2_fallpos` / `protocol_final_v2_fallpos`（Fall=1）
- 训练：50 轮 FedAvg · Linear 头 · Val **Accuracy** 选模 · seeds 42/43/44
- run_profile：`r50lin_v2fp`

历史 phase3/5/6 结果保留归档，不与 UPU 混表。
