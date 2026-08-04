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

## Adam 对齐补跑（推荐用于论文最终比较）

原 Phase 10 统一队列使用 SGD、学习率 0.01，与所提模型原始训练协议中的 Adam、学习率 0.001 不一致。为避免覆盖已经完成的 405 个结果，本目录新增一套独立补跑流程：

- 新训练结果写入 `runs_adam_aligned/`；
- 新汇总和图片写入 `generated_adam_aligned/`；
- 非 SCAFFOLD 统一比较均使用 Adam、学习率 0.001；
- SCAFFOLD 按当前实现要求保留 SGD、学习率 0.01，并在最终汇总时只读复用；
- 已完成的 FedPer 头部个性化和 TinyCFL-adapted 结果只读复用；
- FL-FD-adapted 重新运行 2 个任务的 5 个种子，以补齐多分类 Macro-F1 等分类指标；
- 旧 SGD 条件下的 FedAvg、FedProx、集中式、仅本地和频域敏感性结果不会进入新汇总。

新增训练任务共 310 个：参与客户端对照 60 个、严格未见受试者 200 个、频域敏感性 40 个、FL-FD-adapted 指标补跑 10 个。全部任务仍采用 5 个随机种子，并按配置精确断点续跑；优化器、学习率、训练轮数、批量大小、本地轮数和客户端参与数均纳入完成判定。

上传到服务器后先执行预检：

```bash
cd /home/shaokun/FL-FD
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/preflight_adam_aligned.sh --require-data
```

确认预检通过后后台启动并查看进度：

```bash
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/launch_adam_aligned_background.sh
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/status_adam_aligned.sh
```

绘图脚本不会再回退到缺少中文字形的 DejaVu Sans。服务器应安装 Noto CJK、思源黑体等中文字体；若字体不在常见系统路径，通过环境变量明确指定：

```bash
export CJK_FONT_PATH=/absolute/path/to/NotoSansCJKsc-Regular.otf
```

最终输出同时包含 600 dpi PNG、PDF 和 SVG。图内使用真实活动名称和中文坐标，不使用 A1L、A4L 等内部编号。

## 严格未见受试者补充评估

训练任务完成后，可独立运行不重新训练的补充评估。该阶段在 50 个严格未见受试者检查点上评估模态缺失、噪声和时间错位，并从 30 个二分类预测文件生成 Fall-F1、阈值敏感性和逐受试者汇总。完整设计见 [SUPPLEMENTAL_EVALUATION_PLAN.md](SUPPLEMENTAL_EVALUATION_PLAN.md)。

```bash
cd /home/shaokun/FL-FD
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/launch_supplemental_background.sh
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/status_supplemental.sh
```

该入口只读取 `runs_adam_aligned/` 中已有的检查点和预测文件，输出到 `generated_adam_aligned/supplemental/`，不会覆盖训练结果。
