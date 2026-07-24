# phase5 基线实验

统一基线体系（TCNTE-MP-32、MFedMC、FDARN、FedAvg/FedPer），工作区自包含于 `papers/upfall_spectral_fl/`。

## 快速开始

```bash
# 阶段0：数据 + 测试
bash papers/upfall_spectral_fl/experiments/phase5_baselines/scripts/phase0_build_data.sh

# 前台单次冒烟
/home/shaokun/FL-FD/.venv/bin/python papers/upfall_spectral_fl/code/baselines/run_phase5.py \
  --method fedavg --seed 42 --rounds 5

# 后台串行队列
bash papers/upfall_spectral_fl/experiments/phase5_baselines/scripts/launch_background.sh \
  papers/upfall_spectral_fl/experiments/phase5_baselines/jobs/queue_phase0_smoke.txt

bash papers/upfall_spectral_fl/experiments/phase5_baselines/scripts/status.sh
bash papers/upfall_spectral_fl/experiments/phase5_baselines/scripts/stop.sh
```

## 目录

- `code/baselines/` — 基线源码
- `experiments/phase5_baselines/runs/` — 实验产物
- `experiments/phase5_baselines/jobs/` — 任务队列
- `data/protocol_*_v2_fallpos/` — v2 数据（不覆盖 v1）
