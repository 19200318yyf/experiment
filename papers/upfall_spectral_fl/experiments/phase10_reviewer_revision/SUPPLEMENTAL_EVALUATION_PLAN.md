# Phase 10 补充评估：鲁棒性与跌倒告警指标

更新时间：2026-08-04

## 1. 目的

本补充阶段不增加模型训练任务，直接复用 Adam 对齐复跑保存的检查点与逐样本预测，补充当前论文仍缺少的三类证据：

1. 严格未见受试者条件下的模态缺失、输入噪声和跨模态时间错位鲁棒性；
2. 二分类跌倒类 F1、召回优先的跌倒类 F2 以及固定阈值敏感性；
3. 严格未见受试者条件下的逐受试者性能分布。

所有输出均由真实检查点或真实预测生成。脚本遇到缺失运行、缺失概率或任务数不足时直接报错，不填补、不插值实验结果。

## 2. 实验 A：严格未见受试者鲁棒性

### 2.1 模型与协议

- 模型：FedAvg 训练的受控频域残差模型；
- 任务：二分类与 11 类活动识别；
- 协议：5 折严格未见受试者，每折 5 个随机种子；
- 检查点数：`2 tasks × 5 folds × 5 seeds = 50`；
- 每个检查点均先评估干净输入，再评估 20 个扰动条件。

### 2.2 扰动条件

| 类型 | 设置 |
|---|---|
| IMU 模态缺失 | 25%、50%、75%、100% 样本置零 |
| 视频模态缺失 | 25%、50%、75%、100% 样本置零 |
| IMU 高斯噪声 | 20、10、5 dB SNR |
| 视频高斯噪声 | 20、10、5 dB SNR |
| 视频相对 IMU 时间偏移 | -8、-4、-2、+2、+4、+8 个时间步 |

模态缺失样本按事件编号和随机种子确定，保证同一运行可复现；噪声按样本 RMS 设定 SNR；时间错位采用零填充，不使用循环移位。输出同时保存绝对性能、相对干净输入的保持率和性能下降百分点。

## 3. 实验 B：跌倒告警工作点分析

### 3.1 数据来源

- 参与客户端验证：5 个二分类预测文件；
- 严格未见受试者：5 折乘 5 种子，共 25 个二分类预测文件；
- 总计：30 个 FedAvg 受控频域残差模型预测文件。

### 3.2 输出指标

固定模型工作点使用训练程序保存的 `argmax` 预测，重新核算：

- Accuracy、Sensitivity、Specificity、PPV、NPV；
- Fall-F1、Fall-F2、FNR、FPR；
- Balanced Accuracy、MCC、AUROC、AUPRC；
- 每 100 个非跌倒事件误报数；
- 每 100 个跌倒事件漏检数。

阈值敏感性固定考察跌倒概率阈值 `0.1--0.9`，仅用于展示灵敏度、误报和告警可信度之间的变化，不在严格测试集上选择“最佳阈值”。论文主结果仍使用预先固定的模型工作点。

## 4. 实验 C：逐未见受试者分析

严格未见受试者预测按 `client_id` 分组，在每折、每种子内分别计算跌倒检出和误报指标，再跨五个种子汇总每名测试受试者的均值与标准差。建议论文最终展示：

- 每名未见受试者的 Fall-F1 或 Sensitivity 点图；
- 所有未见受试者的中位数、四分位数与最低值；
- 不根据测试受试者结果调整模型或阈值。

## 5. 服务器后台运行

上传并拉取最新代码后，在服务器执行：

```bash
cd /home/shaokun/FL-FD
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/launch_supplemental_background.sh
bash papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/scripts/status_supplemental.sh
```

补充评估将断点续跑。完整输出位于：

```text
papers/upfall_spectral_fl/experiments/phase10_reviewer_revision/
└── generated_adam_aligned/supplemental/
    ├── clinical/
    ├── participating_robustness/
    ├── participating_robustness_summary/
    ├── strict_robustness/
    ├── strict_robustness_summary/
    └── figures/
```

主要汇总文件：

- `clinical/operating_point_summary.csv`；
- `clinical/threshold_sweep_summary.csv`；
- `clinical/subject_metrics_summary.csv`；
- `strict_robustness_summary/robustness_summary.csv`；
- `strict_robustness_summary/robustness_summary.json`。

图片目录自动生成三张中文图，每张同时保存 600 DPI PNG、PDF 和 SVG：

- `跌倒检测阈值敏感性`；
- `严格未见受试者逐人跌倒检出表现`；
- `严格未见受试者输入扰动鲁棒性`。

## 6. 论文使用顺序

1. 主文优先加入严格未见受试者鲁棒性中的 11 类 Macro-F1 保持率；
2. 二分类表补入 Fall-F1，必要时在附录给出 Fall-F2；
3. 阈值敏感性建议绘制一张“Sensitivity--PPV--每百非跌倒误报数”曲线；
4. 逐受试者结果建议使用箱线图或点图，不再增加大面积数字表；
5. 单位时间误报数和检测延迟仍需连续事件时间戳，本阶段不报告。
