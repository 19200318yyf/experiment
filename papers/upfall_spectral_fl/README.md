# UP-Fall 频域多模态联邦跌倒检测（本论文工作区）

自包含论文工作区，路径：`papers/upfall_spectral_fl/`。

- **唯一外部依赖**：`../../dataset/` 原始 UP-Fall（只读）
- **不与其他论文共用** code / data / experiments

## 快速开始

```bash
cd /home/shaokun/FL-FD
source .venv/bin/activate
export PYTHONPATH="papers/upfall_spectral_fl/code/tools"

# 1. 构建 manifest + 数据
bash papers/upfall_spectral_fl/code/tools/run_pipeline.sh prepare

# 2. 协议验收
python papers/upfall_spectral_fl/code/tools/verify_protocol.py --check-final-load

# 3. Phase0 冒烟（Centralized + FedAvg，1 seed）
bash papers/upfall_spectral_fl/experiments/phase0_protocol/scripts/run_smoke.sh
```

纯代码克隆（尚未生成 `data/`）可先运行：

```bash
python papers/upfall_spectral_fl/scripts/validate_repository.py
```

当前方法凝练阶段已准备完整的 15 次开发实验、自动开发集选型、3 次 final v2 独立测试、
复杂度统计和论文绘图；执行与后台管理命令见
[`experiments/phase9_method_refinement/README.md`](experiments/phase9_method_refinement/README.md)。完整实验优先级、选择规则与作图清单见
[`docs/RESEARCH_AND_EXPERIMENT_PLAN.md`](docs/RESEARCH_AND_EXPERIMENT_PLAN.md)。

## 目录

| 目录 | 用途 |
|------|------|
| `manifest/` | 权威事件清单 |
| `data/` | flfd / proposed 分轨 pkl |
| `code/flfd/` | 图像 CNN 基线 |
| `code/proposed/` | 时域主干、频域描述与融合变体 |
| `code/tools/` | 数据构建与验收 |
| `experiments/` | 分阶段实验 runs |
| `scripts/` | 不依赖训练数据的仓库级自检 |
| `docs/` | 协议、代码结构、实验与作图规划 |

## 历史基线说明

76%–78% 为**旧协议**（五位置、Trial1+2、B=32）下的正确 FedAvg 结果。  
本工作区 Belt-only 新协议需**重新建立基线**，不预设准确率。
