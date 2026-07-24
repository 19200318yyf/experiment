# 论文实验章打包目录

生成命令：`python experiments/paper_chapter_pack/build_pack.py`

## 目录说明

| 路径 | 内容 |
|------|------|
| `summaries/phase7_upu_summary.json` | Phase7 原始汇总（Acc / Macro-F1） |
| `summaries/phase7_upu_summary_enriched.json` | **推荐**：补全二分类 Fall Recall / Specificity / AUC |
| `summaries/phase7_all_runs_metrics.csv` | Phase7 全部 60 runs 指标表 |
| `summaries/phase7_a4l_a1l_a3l_metrics.csv` | A4L/A1L/A3L 逐 seed 指标（含 per-class F1 列） |
| `summaries/multiclass_confusion_matrices.json` | 11 类混淆矩阵 + per-class F1 |
| `phase7_results/{a4l,a1l,a3l}/` | 各 6 runs（3 seed × binary/multiclass）的 result |
| `phase8_final_v2_a4l/` | final_v2 held-out Test：A4L 3 seed × 2 task |
| `code_snippets/A4L_implementation.md` | q_cv / RMSAlign / β 公式与代码对照 |
| `code_snippets/fusion_models.py` | 完整源文件副本 |
| **`GPT_ALL_IN_ONE.md`** | **★ GPT 单文件全集（Markdown，直接粘贴/上传）** |
| `gpt/00_INDEX.md` ~ `gpt/05_*.md` | 分章节 Markdown（可选） |

## 指标说明

- **Phase7 主表**：`metric_split=val_metrics`，dev_v2 验证集，best_round 按 Val Acc 选模。
- **final_v2**：`metric_split=test_metrics`，Trial3 留出测试集，**末轮（round 50）**模型。
- 11 类任务无 Fall Recall/Specificity/AUC（字段为 null）；请用 binary 任务或从混淆矩阵分析 Fall 类（Act1–Act5）。

## Phase7 A4L/A1L/A3L 11类 Val Acc 速查

- **A4L**: 91.67% ± 1.60% (seeds [42, 43, 44])
- **A1L**: 89.84% ± 1.60% (seeds [42, 43, 44])
- **A3L**: 90.04% ± 1.44% (seeds [42, 43, 44])

## final_v2 A4L Test 速查

- **multiclass** Acc: s42=92.68%, s43=92.07%, s44=91.46%
- **binary** Acc: s42=99.39%, s43=98.17%, s44=100.00%
  - s42: Fall Recall=98.66666666666667%, Spec=100.0%, AUC=1.0
  - s43: Fall Recall=96.0%, Spec=100.0%, AUC=1.0
  - s44: Fall Recall=100.0%, Spec=100.0%, AUC=1.0
