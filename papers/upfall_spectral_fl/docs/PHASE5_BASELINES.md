# phase5 基线实验说明（v4）

## 协议

- **协议 A**：`protocol_dev_v2_fallpos` / `protocol_final_v2_fallpos`（Fall=1）
- **协议 B0**：`protocol_heldout_b0_fold{k}_v2_fallpos`（零样本）
- **协议 B1**：`protocol_heldout_b1_fold{k}_v2_fallpos`（T1 适配 / T3 测试）

v1 数据目录只读保留，不覆盖。

## 任务类型

| `--task` | 类别数 | 标签字段 | 主指标 |
|----------|--------|----------|--------|
| `binary`（默认） | 2 | `binary_label`（Fall=1） | Accuracy / Fall Recall |
| `multiclass` | 11 | `multiclass_label`（0–10，对应 Activity 1–11） | Macro-F1 |

队列文件第三列：`binary` 或 `multiclass`。

```bash
# 示例：FedAvg 11 类
.venv/bin/python papers/upfall_spectral_fl/code/baselines/run_phase5.py \
  --method fedavg --task multiclass --eval-protocol participating --seed 42
```


| 方法 | 代码入口 |
|------|---------|
| FedAvg | `baselines/train_federated.py` |
| FedPer | 同上 |
| MFedMC-NN | `baselines/mfedmc/train_mfedmc.py` |
| FDARN-adapted | `baselines/fdarn/train_fdarn.py` |
| MCARN（可选） | `baselines/fdarn/mcarn.py` |
| TCNTE-MP-32 | `baselines/tcnte/` |

## 后台运行

见 `experiments/phase5_baselines/README.md`。
