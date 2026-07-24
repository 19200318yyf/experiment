# UPFall 实验数据包（GPT 可读 · 全文）

> 由 `build_pack.py` 自动生成。可直接整文件粘贴给 GPT 写实验章/方法章。

---

---

# 修正 q_cv 补充实验（corrected_cross_spectrum）

> **重要**：Phase7 旧 A4L（退化 rho q_cv）数值已作废，论文主方法请引用本节。

## q_cv 新定义

```text
S_norm = (F_i * conj(F_v)) / (||F_i|| * ||F_v|| + eps)
q_cv = concat(real(S_norm), imag(S_norm))  → [B,4,10]
```

run_profile: `r50lin_qcvnorm_v2fp` (dev) / `r50lin_qcvnorm_finalv2` (held-out)

## 11 类 dev Val 消融（Trial2）

| 配置 | CLI | Acc mean±std | Macro-F1 | 备注 |
|------|-----|--------------|----------|------|
| A 时域主干 | a1l | 89.84±1.60% | — | Phase7 复用 |
| B 普通注入 | a4pl | 91.26±0.76% | 91.19±0.72% | 本次重跑 |
| C 去RMS | a4nr | 90.45±0.57% | 90.45±0.57% | 本次重跑 |
| D 完整 | a4l | 91.06±0.29% | 91.08±0.21% | 本次重跑 |

## A4L 二分类 dev Val

- Acc 99.39±0.00%, Macro-F1 99.39±0.00%
- Fall Recall 98.67%, Specificity 100.00%, AUC 0.9980

## Trial3 独立测试（A4L final_v2）

- **multiclass**: Acc 93.50±1.52%, Macro-F1 93.61±1.51%
- **binary**: Acc 99.80±0.29%, Macro-F1 99.80±0.29%

## 相对旧 Phase7 A4L（作废）

| 任务 | 旧 A4L (退化q_cv) | 新 A4L (修正q_cv) |
|------|------------------|------------------|
| 11类 Val | 91.67±1.60% | 91.06±0.29% |
| 二分类 Val | 99.19±0.29% | 99.39±0.00% |

详细逐 seed 表见 `corrected_cross_spectrum/实验结果报告.md`。
