# Phase 10 审稿意见补充实验

完整设计见 [REVIEWER_REVISION_PLAN.md](REVIEWER_REVISION_PLAN.md)。本目录准备代码、协议、队列和服务器后台入口；不包含任何尚未运行的实验结果。

## 本地可执行检查

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/generate_jobs.py
python papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/preflight.py
python -m unittest papers.upfall_spectral_fl.experiments.phase10_reviewer_revision.tests.test_revision_utilities -v
```

本地缺少数据时不要执行 `--require-data`，也不要运行训练队列。

## 服务器运行

上传到 `/home/shaokun/FL-FD` 后：

```bash
cd /home/shaokun/FL-FD
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/preflight.sh
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/launch_background.sh
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/status.sh
```

`run_all.sh` 会顺序执行：严格协议数据准备、TinyCFL 前端缺失项准备、完整预检、统一协议、TinyCFL/FL-FD 五种子补跑、严格未见受试者、FedPer 个性化基线、频域敏感性、评估阶段鲁棒性和中文混淆矩阵生成。当前共 405 个正式训练任务；任务按配置完整性断点续跑，不覆盖旧实验。

## 方法名称

代码配置名只用于可追溯：

| 代码 | 论文名称 |
|---|---|
| `A1L` | 基础时域门控模型 |
| `A4L` | 运动变化对齐的跨模态频域受控残差融合模型 |
| `fedavg + A4L` | 所提方法 |

论文正文和图片不得出现 A1L、A4L 等内部实验编号。

## 结果边界

只有 `runs/*/result.json` 完整存在且指标样本数大于零的任务才视为完成。`generated/` 中的表和图必须完全由这些真实结果生成；缺失结果应直接报错。
