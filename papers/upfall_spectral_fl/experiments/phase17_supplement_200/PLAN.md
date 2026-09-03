# Phase17：200 轮待补实验（E1–E5）

对应根目录 `待补实验完整清单_200轮.md`。全部沿用 Phase15 锁定 O2 配置。

## 训练量

| 组 | 内容 | 次数 |
|---|---|---:|
| E2 | 归一化/分量消融（A4PLU、A4PL）dev+严格 | 60 |
| E5 | MACSF 二分类 dev+严格+Trial3 | 35 |
| E1 | IMU / Video / 拼接 dev | 15 |
| E4 | FedProx / SCAFFOLD / FedPer（时域门控） | 65 |
| E3 | 频域敏感性（A4PLR，9 配置）dev | 45 |
| **合计** | | **220** |

## 怎么跑

```bash
cd /home/shaokun/FL-FD

# 1) 生成队列
.venv/bin/python papers/upfall_spectral_fl/experiments/phase17_supplement_200/scripts/build_phase17_queues.py

# 2) 零成本后处理（E6/E7，用 Phase15 产物）
.venv/bin/python papers/upfall_spectral_fl/experiments/phase17_supplement_200/scripts/run_postprocess_phase15.py
.venv/bin/python papers/upfall_spectral_fl/experiments/phase17_supplement_200/scripts/run_verification.py

# 3) 后台挂训练（自动占空闲 GPU，≤100 MiB 视为空闲）
nohup bash papers/upfall_spectral_fl/experiments/phase17_supplement_200/scripts/run_phase17_all.sh \
  > papers/upfall_spectral_fl/experiments/phase17_supplement_200/logs/pool_main.out 2>&1 &

# 4) 看进度
bash papers/upfall_spectral_fl/experiments/phase17_supplement_200/scripts/phase17_status.sh
```

队列优先级：`E2 → E5 → E1 → E4 → E3`（核心机制与二分类最先）。

## 产物

- 训练：`runs/*/result.json`、`DONE.json`
- 后处理：`analysis/postprocess_phase15/E6_*.json`、`E7_*.json`
- 核实：`analysis/verification_v2_v3.json`

E8 鲁棒性在 E5 严格检查点就绪后，对 Phase15/Phase17 的 `model.pt` 跑 `evaluate_robustness.py`。
