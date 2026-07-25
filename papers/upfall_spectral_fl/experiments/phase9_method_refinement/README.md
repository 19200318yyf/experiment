# Phase 9：完整方法凝练实验

本目录承载修正交叉频谱之后的全部新增实验，不修改
`corrected_cross_spectrum/` 中已经完成的历史运行与结果。

## 一次启动全部实验

```bash
cd /home/shaokun/FL-FD
source .venv/bin/activate
bash papers/upfall_spectral_fl/experiments/phase9_method_refinement/scripts/launch_background.sh
bash papers/upfall_spectral_fl/experiments/phase9_method_refinement/scripts/status.sh
```

该入口严格串行执行：

1. 归一化直接频域注入 `A4LN`：3 seeds；
2. 未归一化复交叉频谱 `A4PLU`：3 seeds；
3. 归一化交叉频谱仅实部 `A4PLR`：3 seeds；
4. 仅惯性 `IMUL`、仅视觉 `VIDEOL`：各 3 seeds；
5. 依据开发集的预设规则选择最终方法；
6. 对所选方法运行 final v2 独立测试：3 seeds；
7. 自动生成汇总 CSV/JSON 和论文图。

开发实验共新增 15 次，独立测试新增 3 次，总计 18 次。每次固定 50 轮、
Linear 分类头、Accuracy 选模、seeds 42/43/44。任务按队列顺序串行，不并发抢占 GPU。

## 断点续跑

重新调用后台入口时，`check_completed.py` 会按方法、任务、seed、协议和运行配置检查
`result.json`，完整任务自动跳过，失败或不完整任务重新执行。

## 结果与图片

生成内容位于 `generated/`：

- `summary.csv`、`summary.json`：开发集和独立测试均值与标准差；
- `complexity_profile.csv`：可学习参数、FP32 参数存储量及 CPU/GPU 单样本时延；
- `selected_method.json`：只依据开发集得到的最终方案和选择规则；
- `queue_final.txt`：自动生成的 final v2 队列；
- `figures/`：600 DPI PNG 与矢量 PDF。

图内不放重复标题，使用中文方法名和真实活动类别名。缺少真实结果时绘图脚本直接跳过，
不会填充或估算数据。

## 代码标识与论文名称

| 代码标识 | 正文名称 |
|---|---|
| `A4LN` | 归一化直接频域注入 |
| `A4PLU` | 未归一化复交叉频谱直接注入 |
| `A4PLR` | 归一化交叉频谱仅实部直接注入 |
| `IMUL` | 仅惯性模态 |
| `VIDEOL` | 仅视觉模态 |

这些内部标识不写入论文正文。
