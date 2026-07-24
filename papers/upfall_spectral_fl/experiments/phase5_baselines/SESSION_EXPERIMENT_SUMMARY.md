# Phase5 基线实验会话总结

> 生成时间：2026-06-21  
> 工作区：`papers/upfall_spectral_fl/`  
> 产物目录：`experiments/phase5_baselines/runs/`（共 **60** 个 run）  
> 汇总脚本：`summarize_baselines.py` → `summaries/baseline_summary.json`

---

## 1. 全局实验配置

| 配置项 | 值 |
|--------|-----|
| 数据协议 | `protocol_dev_v2_fallpos`（label v2，Fall=1） |
| 客户端 | 15 人（排除 S5/S9），每轮采样 12/15 |
| 环境 | `/home/shaokun/FL-FD/.venv`，`CUDA_VISIBLE_DEVICES=0` |
| 后台调度 | `scripts/launch_background.sh` + `run_queue.sh` 串行 |
| 联邦默认 | `rounds=5`, `local_epochs=3`, `lr=1e-3`, `batch_size=4` |
| 集中训练默认 | `epochs=20`（TCNTE 系列），`lr=1e-4` |
| 随机种子 | 主实验 seed=42；补跑含 43/44 |

### 任务类型

| `--task` | 类别 | 标签字段 | 主指标 |
|----------|------|----------|--------|
| `binary` | 2 类（Fall vs ADL） | `binary_label`（Fall=1） | Accuracy |
| `multiclass` | 11 类活动 | `multiclass_label`（0–10） | Macro-F1 |

### 模态说明（重要）

| 方法族 | 数据路径 | 实际模态 |
|--------|----------|----------|
| FedAvg / FedPer / MFedMC | `data/.../proposed/` | **IMU + Video**（MobileNetV2 `[32,1280]`） |
| FDARN / MCARN | `data/.../proposed/` | **分客户端单模态**（client 0–7 IMU，8–14 Video） |
| TCN / Transformer / TCNTE | `data/.../proposed_skeleton/` | **仅骨架**（MediaPipe 33 关节 × 32 帧） |
| TCNTE+IMU concat/gate | `proposed_skeleton/` | **骨架 + IMU**（无 Video） |

---

## 2. 评估协议

| 协议 | 含义 | 本会话是否跑通 |
|------|------|----------------|
| **A / participating** | 15 人联邦，Trial1 训练 / Trial2 验证 | ✅ |
| **B0 / heldout_b0** | 12 人训练，3 人零样本测试（5 折） | ✅ FedAvg |
| **B1 / heldout_b1** | 12 人联邦 + held-out T1 适配 / T3 测试（5 折） | ✅ FedPer |

B1 适配预算（锁定）：`adapt_epochs=10`, `adapt_lr=1e-4`, Head-only。

---

## 3. 后台队列执行记录

### 3.1 2026-06-18：`queue_dev_full.txt`（二分类开发）

| 方法 | seed | 状态 |
|------|------|------|
| fedavg | 42 | ✅ |
| fedper | 42 | ❌ 首次失败（GPU/CPU 聚合），后修复重跑 |
| mfedmc_nn | 42 | ✅ |
| tcn / transformer / tcnte / tcnte_focal | 42 | ✅ |
| fdarn | 42 | ✅ |

### 3.2 2026-06-18：`queue_retry_extend.txt`（重试 + B0/B1）

| 任务 | 状态 |
|------|------|
| fedper, tcnte_imu_concat/gate, mfedmc_rf, mcarn | ✅ |
| mfedmc_nn + 模态异构 / 20% 视觉缺失 | ✅ |
| fedavg B0 fold 0–4 | ✅ |
| fedper B1 fold 0–4 | ✅ |

### 3.3 2026-06-20：`queue_supplement.txt`（补跑二分类）

- tcnte_focal seeds 42/43/44  
- tcnte seeds 43/44  
- mfedmc_nn（模态异构、视觉缺失、seed 43）  
- fedavg / fedper seed 43  

### 3.4 2026-06-20：`queue_multiclass_smoke.txt` + `queue_multiclass_full.txt`（11 类）

**全方法 12 项（seed=42，全部完成）：**

fedavg → fedper → mfedmc_nn → mfedmc_rf → fdarn → mcarn → tcn → transformer → tcnte → tcnte_focal → tcnte_imu_concat → tcnte_imu_gate

---

## 4. 方法清单与入口

| 方法 | 类型 | 代码入口 |
|------|------|----------|
| fedavg / fedper | 联邦 | `baselines/train_federated.py` |
| mfedmc_nn / mfedmc_rf | 联邦 | `baselines/mfedmc/` |
| fdarn / mcarn | 集中（分模态客户端） | `baselines/fdarn/train_fdarn.py` |
| tcn / transformer / tcnte / tcnte_focal | 集中（骨架） | `baselines/tcnte/train_central.py` |
| tcnte_imu_concat / gate | 集中（骨架+IMU） | `baselines/tcnte/fusion_train.py` |

统一 CLI：`code/baselines/run_phase5.py`

---

## 5. 实验结果汇总

> 以下为 `summarize_baselines.py` 聚合值（同配置多次 run 取 seed 内均值）。  
> 二分类看 **Accuracy (%)**；11 类看 **Macro-F1 (%)**。

### 5.1 协议 A · 二分类（IMU+Video 类方法）

| 方法 | 模态 | seed=42 附近 | 备注 |
|------|------|-------------|------|
| FedAvg | IMU+Video | **~98.4%** | 4 runs，含 seed 43 |
| MFedMC-NN | IMU+Video | **~92.2%** | 含模态异构/缺失补跑 |
| MCARN | 分模态客户端 | **~94.5%** | |
| FDARN | 分模态客户端 | **~90.2%** | |
| FedPer | IMU+Video | **~81.7%** | seed 43 降至 ~60% |
| MFedMC-RF | IMU+Video | **~53.7%** | 验证用 |

### 5.2 协议 A · 二分类（骨架 / 骨架+IMU）

| 方法 | 模态 | Accuracy (%) |
|------|------|-------------|
| Transformer | 骨架 | ~99.4 |
| TCNTE+IMU concat | 骨架+IMU | ~98.4 |
| TCNTE | 骨架 | ~98.8 |
| TCNTE+IMU gate | 骨架+IMU | ~96.9 |
| TCN | 骨架 | ~93.2 |

### 5.3 协议 B0 / B1 · 二分类

| 协议 | 方法 | 5 折均值 Accuracy |
|------|------|-------------------|
| B0 | FedAvg | **~98.8%** |
| B1 | FedPer（Head-only 适配） | **~91.4%** |

### 5.4 协议 A · 11 类多分类

| 方法 | 模态 | Macro-F1 (%) |
|------|------|-------------|
| TCNTE+IMU concat | 骨架+IMU | **82.43** |
| TCNTE+IMU gate | 骨架+IMU | **82.28** |
| MCARN | 分模态客户端 | **63.14** |
| FDARN | 分模态客户端 | **~59.7** |
| Transformer | 骨架 | **59.36** |
| TCN | 骨架 | **50.67** |
| FedAvg | IMU+Video | **~44.5** |
| TCNTE / Focal | 骨架 | **~42.2** |
| FedPer | IMU+Video | **~24.9** |
| MFedMC-NN | IMU+Video | **~17.0** |
| MFedMC-RF | IMU+Video | **~5.0** |

---

## 6. 阶段 0 基础设施（本会话前/中完成）

- [x] `label_schema_v2`、`subject_folds_v1.json`、B0/B1 manifest  
- [x] `test_label_schema_v2.py`、`test_protocol_integrity.py` 通过  
- [x] `comm_tracker`（实际张量字节）、后台 PID 脚本  
- [x] 环境快照：`environment_before.txt`、`requirements_phase5_lock.txt`  
- [x] 后续接入 `--task multiclass`（11 类）

---

## 7. 已知问题与说明

1. **FedPer 首次失败**：CUDA/CPU 聚合 device 不一致，已修复并重跑。  
2. **TCNTE+IMU 首次失败**：骨架 tensor 维度/数据加载问题，已修复。  
3. **tcnte_focal** 在 `result.json` 中 `method` 仍记为 `tcnte_tcnte`，与 tcnte 在汇总中合并。  
4. **模态不统一**：TCNTE 系列为 v4 计划的骨架适配，与 MFedMC/FDARN 的 IMU+Video 管线不同；对比时需分表。  
5. **FDARN** 为 8 IMU + 7 Video 单模态客户端，非每人 IMU+Video 融合。  
6. 目录中存在少量 **a1/a2/a3** run（2026-06-21），为会话外追加，未纳入上述队列。

---

## 8. 常用命令

```bash
# 查看后台状态
bash experiments/phase5_baselines/scripts/status.sh

# 汇总全部 run
export PYTHONPATH="papers/upfall_spectral_fl/code/tools"
.venv/bin/python experiments/phase5_baselines/summarize_baselines.py

# 单次实验示例（IMU+Video 二分类）
.venv/bin/python papers/upfall_spectral_fl/code/baselines/run_phase5.py \
  --method fedavg --task binary --eval-protocol participating --seed 42

# 11 类示例
.venv/bin/python papers/upfall_spectral_fl/code/baselines/run_phase5.py \
  --method fedavg --task multiclass --seed 42
```

---

## 9. 目录索引

```
experiments/phase5_baselines/
├── runs/                    # 60 个 timestamp run 目录
├── summaries/               # baseline_summary.json
├── jobs/                    # 各队列 txt
├── logs/                    # background_20260618.log, background_20260620.log
├── scripts/                 # launch/status/stop/run_queue.sh
└── SESSION_EXPERIMENT_SUMMARY.md   # 本文档
```
