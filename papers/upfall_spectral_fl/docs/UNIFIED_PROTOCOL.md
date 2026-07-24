# UPFall 统一实验协议（UPU v1）

> **UPU** = *UPFall Unified Protocol*  
> 目标：在 UP-Fall 上让所有**可纳入主表**的方法共享同一套数据划分、训练预算、选模规则与报告指标，使横向对比有意义。  
> 本文档是 `PROTOCOL.md`（数据层规范）之上的**实验层统一规范**。

---

## 1. 设计原则

| 原则 | 说明 |
|------|------|
| **一层数据、多层模态** | 所有 UP-Fall 主表方法共用同一 manifest 与 Trial 划分；允许输入表示不同（IMU 时序 / GAF 图 / 骨架 / 视频帧） |
| **开发不看 Test** | dev 阶段只用 Trial2 选模；Trial3 仅在 final 阶段评一次 |
| **联邦优先、集中附表** | 主表以 FedAvg 15 客户端为默认；纯集中式方法进附属表，但沿用相同划分 |
| **历史实验保留、新跑对齐 UPU** | phase3/5/6 结果只读归档；**phase7 及以后**统一按 UPU 执行 |
| **外部数据集独立表** | UR-Fall / HARUP / 窗口级 UP-Fall 等文献复现不进 UPU 主表 |

---

## 2. 规范命名与目录

### 2.1 数据协议（canonical）

| 阶段 | 目录名 | 常量（`paths.py`） |
|------|--------|-------------------|
| 开发 | `protocol_dev_v2_fallpos` | `PROTOCOL_CANONICAL_DEV` |
| 最终 | `protocol_final_v2_fallpos` | `PROTOCOL_CANONICAL_FINAL` |

- **标签 schema**：`fall_positive_v2`（Fall=1, ADL=0）
- **11 类**：`multiclass_label` 0–10，与 v1 **完全一致**
- v1 目录（`protocol_dev_v1`）**只读保留**，新实验不再使用

### 2.2 运行配置标签（run_profile）

| run_profile | 含义 | 用途 |
|-------------|------|------|
| **`r50lin_v2fp`** | 50 轮 · Linear 头 · dev_v2 · Accuracy 选模 | **UPU 主表（推荐）** |
| `r50lin_devv1` | 50 轮 · Linear · dev_v1 | 历史 614 复现，归档 |
| `r5mlp_v2fp` | 5 轮 · MLP · dev_v2 · Macro-F1（11类） | 历史 phase5 短训，归档 |

**UPU 主表唯一推荐配置：`r50lin_v2fp`**

---

## 3. 数据划分（所有 UPU 方法强制一致）

### 3.1 开发集 `protocol_dev_v2_fallpos`

| Trial | 角色 | 样本数（proposed） |
|-------|------|-------------------|
| Trial 1 | **Train** | 165（15 客户端 × 11 事件，S08 缺 1 条时按 manifest） |
| Trial 2 | **Val**（选模） | 164 |
| Trial 3 | **隐藏** | 不加载、不参与选模 |

### 3.2 最终集 `protocol_final_v2_fallpos`

| Trial | 角色 | 样本数 |
|-------|------|--------|
| Trial 1+2 | **Train**（固定轮数，不早停） | 329 |
| Trial 3 | **Test**（每配置评一次） | 164 |

### 3.3 联邦客户端

| 项 | 值 |
|----|-----|
| 客户端数 | 15（受试者 1–17，排除 S5、S9） |
| 每轮参与 | 12 / 15（随机采样，seed 固定） |
| 每客户端 dev 事件 | 11 train + 11 val |

### 3.4 样本粒度

- **事件级 1 样本** / 事件（Belt IMU + Camera1）
- 禁止窗口级滑动样本进入 UPU 主表

---

## 4. 统一训练超参（UPU-Core）

适用于：**Proposed A0L–A4L、FedAvg、TinyCFL-full、FL-FD（FedAvg）**

| 参数 | UPU 统一值 | 备注 |
|------|-----------|------|
| 算法 | **FedAvg** | 扩展实验可另开 FedProx/SCAFFOLD 附表 |
| 联邦轮数 | **50** | dev 与 final 均固定 50，不早停 |
| local_epochs | **3** | 每轮每客户端 |
| batch_size | **4** | |
| 优化器 | Adam, lr=**1e-3** | FL-FD 沿用原实现默认 |
| 分类头 | **Linear** `128→C` | Proposed 系 A*L 变体 |
| 选模指标 | **Val Accuracy** | 二分类与 11 类均用 Accuracy |
| 报告指标 | Acc；二分类额外报 Fall-Recall / Specificity / AUC | |
| 随机种子 | **42, 43, 44** | 主表必须 3 seeds，报告 mean±std |
| 归一化 | Proposed：LayerNorm；FL-FD：BatchNorm | 随各方法原架构，不改 |

### 4.1 选模流程（dev）

```
for round in 1..50:
    联邦训练一轮
    在 Trial2 (val) 上评估
best_round = argmax(val_accuracy)
主表报告 = best_round 的 val 指标（及对应 checkpoint）
```

- **禁止**用 Trial3 或 test 参与选轮
- **禁止**在 dev 阶段对 test 做任何指标报告

### 4.2 最终评估（final）

```
在 Trial1+2 上训练满 50 轮（可用 dev 确定的 best_round 或固定第 50 轮，需在表注写明）
在 Trial3 (test) 上评一次
```

> 推荐：dev 定 best_round 后，final 用相同轮数在 T1+2 重训或加载策略——**phase7 实现时二选一并全表统一**。

---

## 5. 分方法适配规则

### 5.1 Tier-A：UPU 主表（联邦 · 同超参）

| 方法 | 数据子目录 | 输入 | CLI 入口 | UPU 状态 |
|------|-----------|------|----------|----------|
| **A0L–A4L** | `proposed/` | IMU `[140,6]` + Video `[32,1280]` | `run_phase5.py --method a4l --eval-protocol participating` | phase6 有 dev_v1 版；**待重跑 v2** |
| **FedAvg** | `proposed/` | 同上 | `run_phase5.py --method fedavg` | phase5 5轮 MLP；**待 UPU 重跑** |
| **TinyCFL-full** | `proposed/` | 轻量 IMU+Video CNN | `run_phase5.py --method tinycfl_full` | 同上 |
| **FL-FD TS+C1** | `flfd/TS+C1/` | 3×70×70 GAF 图像 | `flfd/run.py --protocol dev_v2` | v2 二分类已有；**11类 + final 待补** |

**统一命令模板（Proposed）：**

```bash
cd /home/shaokun/FL-FD
source .venv/bin/activate

.venv/bin/python papers/upfall_spectral_fl/code/baselines/run_phase5.py \
  --method a4l \
  --eval-protocol participating \
  --task multiclass \
  --seed 42 \
  --rounds 50 \
  --primary-metric accuracy \
  --run-profile r50lin_v2fp
```

### 5.2 Tier-B：UPU 附属表（同划分 · 训练范式不同）

| 方法 | 数据子目录 | 训练 | UPU 适配规则 |
|------|-----------|------|-------------|
| **TCNTE / TCNTE+IMU** | `proposed_skeleton/` (+ `proposed/` for IMU) | **集中式** | 同 T1/T2 划分；**50 epochs**；Val Accuracy 选模；seed 42/43/44 |
| **skeleton_fusion S0–S4** | `proposed_skeleton/` | 联邦 50 轮 | 迁移至 dev_v2 + Linear + Accuracy；与 Proposed 同 Fed 超参 |
| **VLM（MiniCPM 等）** | Camera1 RGB 帧 | 集中 SFT | 同 Trial 划分构造 SFT 样本；**仅视频模态**；独立附表 |

**集中式预算对齐（TCNTE）：**

- 不使用 FL 轮次；在 Trial1 全集上训练 **50 epoch**
- batch_size=4, lr=1e-4 (Adam)，与现 phase5 TCNTE 一致
- 选模：Trial2 Val **Accuracy**（11 类与二分类均用 Acc，不再用 Macro-F1 作主指标）

### 5.3 Tier-C：不进 UPU 主表（文献/外部协议）

| 方法 | 原因 | 论文中如何呈现 |
|------|------|---------------|
| Fall_Multimodal (FI 2025) | UR/HARUP 数据集；UP 为窗口级 | 独立表，注明数据集 |
| ESWA2021 等 | 外部数据集 | 复现表 |
| phase5 5轮 MLP 结果 | 历史短训 | 归档，标注「非 UPU」 |
| phase6 dev_v1 结果 | 标签极性不同 | 可与 UPU 对照，但不作主表 |

---

## 6. 论文表格结构（推荐）

### 表 1 — UPU 主表（dev · 50轮 · Linear · FedAvg · dev_v2）

**任务**：二分类 + 11 类，各报告 Acc (mean±std, 3 seeds)

| 方法 | 模态 | 二分类 Acc | 11 类 Acc |
|------|------|-----------|----------|
| FedAvg | IMU+Video | | |
| TinyCFL-full | IMU+Video | | |
| FL-FD | GAF+Cam | | |
| A0L | IMU+Video | | |
| A1L | IMU+Video | | |
| A2L | IMU+Video | | |
| A3L | IMU+Video | | |
| **A4L** | IMU+Video | | |

### 表 2 — UPU 附属表（同划分 · 不同范式）

| 方法 | 范式 | 模态 | 11 类 Acc |
|------|------|------|----------|
| TCNTE+IMU concat | 集中 50ep | 骨架+IMU | |
| TCNTE | 集中 50ep | 骨架 | |
| MiniCPM SFT fall_focus | 集中 SFT | Video | |

### 表 3 — 最终 held-out（final_v2 · Trial3）

- 表 1 中 top-2 方法 + 最强基线在 `protocol_final_v2_fallpos` 上各评一次
- **全方法 final 大表可选**，成本高，建议主文只报 representative

### 表 4 — 外部数据集复现（Fall_Multimodal 等）

- 与 UPU 主表**物理隔离**

---

## 7. 与历史 phase 的对照

| 历史配置 | 与 UPU 差异 | 处理方式 |
|----------|------------|----------|
| phase6 `r50lin_devv1` | dev_v1 标签极性 | 数值接近（11类 ~91%），**UPU 以 v2 重跑为准** |
| phase5 `r5mlp_v2fp` | 5轮 MLP Macro-F1 | 归档；11类 ~40% 为欠训 artifact |
| phase3 dev_v1 50轮 MLP | 头不同 | 仅用于消融叙事 |
| skeleton_fusion dev_v1 | 协议版本 | 迁移 v2 后重跑 S2–S4 |

**迁移预期**：UPU v2 与 phase6 v1 的 11 类 Acc 应相差 **<1%**（仅标签极性/二分类指标定义不同，11 类完全一致）。

---

## 8. 数据与代码待办（实施 UPU 前必须完成）

| 优先级 | 项 | 命令/位置 |
|--------|-----|----------|
| **P0** | 补齐 `protocol_final_v2` 的 `flfd/TS+C1/{train,test}.pkl` | `build_flfd_data_v2.py --final` |
| **P0** | 补齐 `protocol_final_v2` 的 `proposed_skeleton/test.pkl` | `build_skeleton_proposed_data_v2.py --final` |
| **P0** | `run_phase5.py` 支持 `--eval-protocol final_v2` | 代码改造 |
| **P1** | `skeleton_fusion` 接入 dev_v2 / final_v2 | `run_skeleton.py` |
| **P1** | 新增 `RUN_PROFILE_R50LIN_V2FP` 与 phase7 目录 | `paths.py` |
| **P2** | VLM SFT 数据管线对齐 dev_v2 Trial 划分 | `towards_vlm_upfall` |
| **P2** | Fall_Multimodal 事件级 UP-Fall 适配 | mdpi2025 仓库 |

---

## 9. Phase7 实验队列（UPU 首批）

目录：`experiments/phase7_unified/`  
队列模板：`experiments/phase7_unified/jobs/queue_main.txt`

**首批必跑（3 seeds × 2 tasks × 8 methods = 48 runs + 可选消融）**

| 组别 | 方法 | task |
|------|------|------|
| 主表 | fedavg, tinycfl_full, a0l, a1l, a2l, a3l, a4l | binary + multiclass |
| 基线 | flfd（经 flfd/run.py dev_v2） | binary + multiclass |
| 附属 | tcnte, tcnte_imu_concat | binary + multiclass |

---

## 10. 协议兼容性速查

| 问题 | UPU 规定 |
|------|---------|
| 用 dev_v1 还是 dev_v2？ | **dev_v2**（Fall=1） |
| 几轮？ | **50** |
| MLP 还是 Linear？ | **Linear（A*L）** |
| 11类选 Acc 还是 Macro-F1？ | **Accuracy** |
| 几个 seed？ | **3**（42/43/44） |
| Trial3 何时用？ | 仅 **final_v2** |
| TCNTE 能进主表吗？ | **附属表**（集中式） |
| VLM 能进主表吗？ | **附属表**（仅视频） |
| Fall_Multimodal UR 98% 能进主表吗？ | **否**（外部数据集） |

---

## 11. 相关文档

- 数据层规范：`docs/PROTOCOL.md`
- 全实验汇总：`experiments/实验总结.md`
- 协议验收：`code/tools/verify_protocol.py`
- 原始设计动机：`/home/shaokun/FL-FD/实验6.14.md` §新建实验协议
