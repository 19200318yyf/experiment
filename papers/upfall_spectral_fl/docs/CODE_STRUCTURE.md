# 代码结构与有效入口

## 1. 当前有效工作区

论文实验的唯一有效工作区是 `papers/upfall_spectral_fl/`。仓库根目录下的
`main.py`、`model.py`、`fedavg.py`、`run_experiment.py` 以及根目录 `scripts/`
属于早期实现，暂时只保留用于追溯，不作为新实验入口。

## 2. 目录职责

| 目录 | 职责 | 是否允许写入运行产物 |
|---|---|---|
| `code/proposed/` | 本文时域与跨模态频域融合模型 | 否 |
| `code/baselines/` | 联邦、外部和单模态基线 | 否 |
| `code/flfd/` | FL-FD 适配实现 | 否 |
| `code/tools/` | 数据、协议、汇总和验证工具 | 否 |
| `manifest/` | 可版本控制的事件级划分 | 仅由构建脚本更新 |
| `data/` | 可再生成的数据产物 | 是，Git 忽略 |
| `experiments/<stage>/jobs/` | 可审计的实验队列 | 否 |
| `experiments/<stage>/scripts/` | 启动、监控和汇总脚本 | 否 |
| `experiments/<stage>/runs/` | 单次运行结果 | 是，Git 忽略 |
| `experiments/<stage>/logs/` | 后台日志 | 是，Git 忽略 |
| `experiments/<stage>/pids/` | 本阶段 PID | 是，Git 忽略 |

## 3. 有效协议与尺寸

- 开发协议：`protocol_dev_v2_fallpos`，Trial1 训练、Trial2 验证。
- 最终协议：`protocol_final_v2_fallpos`，Trial1+2 训练、Trial3 测试。
- 客户端：15 个受试者客户端，每轮选择 12 个。
- 训练：FedAvg、50 轮、local epochs=3、batch size=4、Adam 1e-3。
- 频域描述：32 步对齐，4 段，每段 8 步，每段 rFFT 5 个频点，实部和虚部拼接为 10 维。
- 频域尺寸的代码唯一来源：`code/proposed/spectral_config.py`。

## 4. 实验标识与论文名称

代码中的短标识只用于复现实验，不直接写入论文正文。

| 代码标识 | 论文中建议名称 |
|---|---|
| `A1L` | 时域门控融合基线 |
| `A4PL` | 未归一化直接频域注入 |
| `A4LN` | 归一化直接频域注入 |
| `A4PLU` | 未归一化复交叉频谱直接注入 |
| `A4PLR` | 归一化交叉频谱仅实部直接注入 |
| `A4L` | 受控频域残差融合 |
| `IMUL` | 仅惯性模态模型 |
| `VIDEOL` | 仅视觉模态模型 |

## 5. 运行产物最低要求

每次后台实验必须能够追溯到：完整命令、队列文件、PID、日志路径、输出目录、
Git commit、随机种子、协议、运行配置和结果文件。禁止用 `pkill` 管理任务；只能
操作当前实验阶段 PID 文件中记录的进程。

## 6. 后续结构迁移

1. 先保持现有 import 兼容，完成方法凝练实验。
2. 再把 `code/` 改造成正式 Python package，删除脚本中的 `sys.path` 注入。
3. 最后将根目录旧实现和过期 phase 移入带说明的归档区。

分阶段迁移可以避免一次性移动文件导致历史队列和结果汇总脚本失效。
