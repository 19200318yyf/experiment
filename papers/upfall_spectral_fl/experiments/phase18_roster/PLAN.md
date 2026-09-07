# Phase18 roster：最小名单补齐（B2 P3 + B1 二分类）

与 `实验总规划.md` 批次 2、批次 1 对应。先跑 11 类 P3（15 次），再跑二分类（100 次）。

优化器与 Phase16 已进表的同方法设置对齐，避免 T1 三协议不可比：

- TinyCFL：Adam 1e-3，constant LR，200 轮
- FedMultimodal-Attn：O2（Adam 5e-4，warmup 5，cosine）
- FL-FD：SGD 1e-3

```bash
cd /home/shaokun/FL-FD
# 单独看进度
bash papers/upfall_spectral_fl/experiments/phase18_roster/scripts/phase18_status.sh
# 单独汇总
.venv/bin/python papers/upfall_spectral_fl/experiments/phase18_roster/scripts/aggregate_phase18.py
```

优先训练链（E3 剩余 9 次 → 本目录 115 次）见 `scripts/launch_priority_chain.sh`。
