# Phase12：论文最终干净版（MACSF 实部 5 维）

本目录是独立训练阶段，**不覆盖 Phase11**。Phase11 的 `A4PLR`（虚部补零、`Linear(10,128)`）只作历史消融。

最终方法内部标识仍是 `A4PLR`，但频谱描述为归一化交叉频谱实部 `[B,4,5]`，投影为 `Linear(5,128)`。

## 训练：105 次

| 组 | 方法 | 协议 | 次数 |
|---|---|---|---:|
| A1 | A4PLR | 参与客户端 | 10 |
| A2 | A4PLR | 严格未见受试者 | 50 |
| A3 | A4PLR | Trial3 | 10 |
| B1 | IMUL | 参与客户端 | 10 |
| B2 | VIDEOL | 参与客户端 | 10 |
| B3 | A0L | 参与客户端 | 10 |
| B4 | A1L 仅 11 类 | 参与客户端（Macro-F1 选模） | 5 |

A1L 二分类与严格协议复用 Phase10，不重跑。

## 运行

```bash
cd /home/shaokun/FL-FD
bash papers/upfall_spectral_fl/experiments/phase12_thesis_final_real5d/scripts/cloud_preflight.sh
nohup bash papers/upfall_spectral_fl/experiments/phase12_thesis_final_real5d/scripts/run_phase12_all.sh \
  > papers/upfall_spectral_fl/experiments/phase12_thesis_final_real5d/logs/master.out 2>&1 &
echo $! > papers/upfall_spectral_fl/experiments/phase12_thesis_final_real5d/state/master.pid
```

默认使用空闲 GPU `5,7`，每卡一个串行分片。
