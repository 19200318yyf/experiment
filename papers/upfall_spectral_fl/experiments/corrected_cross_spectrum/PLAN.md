# 修正 q_cv 补实验执行规划

> 对应根目录 `论文补充实验完整执行清单.md` · 代码已切换为**归一化复交叉频谱**（非旧 rho/相干）

## 与旧 Phase7 的关系

| 项目 | 旧 Phase7 | 本次 corrected_cross_spectrum |
|------|-----------|------------------------------|
| q_cv | 相干+相位（退化 rho≈1） | `real/imag(S_norm)` |
| run_profile | `r50lin_v2fp` | `r50lin_qcvnorm_v2fp` |
| 目录 | `phase7_unified/` | `corrected_cross_spectrum/` |
| A1L 等基线 | **可复用** | 不重跑 |

## 18 次训练映射

| 编号 | 方法 CLI | 任务 | 协议 | seeds | 队列文件 |
|------|----------|------|------|-------|----------|
| E2 | `a4l` | 11类 | dev_v2 Val | 42/43/44 | `queue_dev_multiclass.txt` |
| E3 | `a4pl` | 11类 | dev_v2 Val | 42/43/44 | 同上 |
| E4 | `a4nr` | 11类 | dev_v2 Val | 42/43/44 | 同上 |
| E1 | `a4l` | 二分类 | dev_v2 Val | 42/43/44 | `queue_dev_binary.txt` |
| E6 | `a4l` | 11类 | final_v2 Test | 42/43/44 | `queue_heldout.txt` |
| E5 | `a4l` | 二分类 | final_v2 Test | 42/43/44 | 同上 |

## 消融配置（11 类）

| 配置 | CLI | residual_mode | LN | RMS | β |
|------|-----|---------------|----|-----|---|
| A 时域主干 | `a1l` | — | — | — | — | **复用 Phase7** |
| B 普通注入 | `a4pl` | plain | ✗ | ✗ | ✗ |
| C 去 RMS | `a4nr` | no_rms | ✓ | ✗ | ✓ |
| D 完整 | `a4l` | full | ✓ | ✓ | ✓ |

## 执行方式（串行后台）

**一次只跑 1 个 run，跑完自动跑下一个**（不会并发占 GPU，不会动其他项目进程）。

```bash
bash papers/upfall_spectral_fl/experiments/corrected_cross_spectrum/scripts/launch_background.sh
bash papers/upfall_spectral_fl/experiments/corrected_cross_spectrum/scripts/status.sh
```

队列文件：`jobs/queue_all.txt`（18 行，顺序固定）

1. 11 类 9 次（E2→E3→E4）
2. 二分类 3 次（E1）
3. held-out 6 次（E5/E6，末轮 round50 模型）

**安全说明：** 启动/停止仅通过 `pids/background.pid` 管理本目录任务，不使用 `pkill` 等全局杀进程命令。

## 监控

```bash
tail -f papers/upfall_spectral_fl/experiments/corrected_cross_spectrum/logs/run_all_$(date +%Y%m%d).log
cat papers/upfall_spectral_fl/experiments/corrected_cross_spectrum/pids/background.pid
```

## 跑完后仍需手工/脚本分析（不占用 GPU）

- 三 seed 逐表、收敛曲线（均值±std）
- `round_history[].fusion_stats` 中的 beta / residual_ratio
- 参数量、推理时延、通信量（可从 comm_profile.json 读）
- 11 类混淆矩阵与 per-class F1（result.json 已有）

## 预计耗时

单次 A4 类 FedAvg 50 轮约 15–25 分钟（视 GPU），18 次约 **5–8 小时**。
