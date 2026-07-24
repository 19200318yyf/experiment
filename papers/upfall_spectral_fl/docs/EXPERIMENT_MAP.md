# 实验阶段 → 目录 → 论文映射

| 阶段 | 目录 | 种子 | 协议 | 论文用途 |
|------|------|------|------|---------|
| Phase0 | `experiments/phase0_protocol/` | 1 | dev | 协议冒烟 |
| Phase1A | `experiments/phase1a_baseline/` | 3 | dev | 基线、多模态、B/E |
| Phase1B | `experiments/phase1a_baseline/` (scaffold) | 3 | dev | SCAFFOLD 补充 |
| Phase3 | `experiments/phase3_fusion_models/` | 1→3 | dev | A0–A3 筛选 |
| 主实验 | `experiments/phase3_fusion_models/` | 10 | final | 表1、表2 |
| 扩展 | 过关后新建 phase4+ | 3–5 | dev/final | 消融、二分类等 |

## 数据产物

| 产物 | 路径 |
|------|------|
| manifest | `manifest/events_{dev,final}_v1.jsonl` |
| 统计 | `manifest/stats.json` |
| FL-FD dev | `data/protocol_dev_v1/flfd/{TS+C1,...}/{train,val}.pkl` |
| FL-FD final | `data/protocol_final_v1/flfd/.../{train,test}.pkl` |
| Proposed | `data/protocol_*/proposed/{train,val,test}.pkl` |
| 视觉特征 | `data/features/camera_mobilenet_v2/` |

## Run 快照

每次运行：`experiments/{phase}/runs/{timestamp}_{tag}/`

- `run_config.json`
- `result.json`
- （可选）`train.log`
