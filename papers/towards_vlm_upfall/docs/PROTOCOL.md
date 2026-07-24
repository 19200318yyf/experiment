# Towards VLM UPFall 协议（adapted_upfall）

- **复现类型**：UPFall-adapted VLM baseline，非 HUST-FALL / Action-R1 严格复现
- **论文写法**：Inspired by Action-R1; reported as adapted external VLM baseline
- **输入**：仅 Camera1 视频；`max_frames` 从视频采样，`input_frames` 送入 VLM
- **划分**：`protocol_dev_v2_fallpos`（T1 train / T2 val）
- **标签**：`fall_positive_v2`；11 类 = activity-1
- **template_v1**：低成本 template-guided SFT
- **gemini_v1**：Gemini 结构化视觉描述（`upfall_structured_train_gemini_v1.jsonl`，仅 train）

## caption 来源对比（实验 B）

| caption_source | thinking 内容 | 标签来源 |
|----------------|---------------|----------|
| template_v1 | 固定 scene/body/event 模板 | 本地 activity 标签 |
| gemini_v1 | Gemini `caption_text` | 本地 activity 标签（非 Gemini 判断） |

注意：当前 gemini 文件与 manifest 有 **22 条 event_id 不一致**（S08/S11 vs S05），缺失条目自动 **template_v1 回退**。

## 非 Action-R1 严格复现的原因

Action-R1 完整链路需要 HumanOmni/Action-Cold-Start、HUST-FALL RLVR 等组件。本工作区无 HUST-FALL，仅做 **UPFall 内部适配** 实验。

## 方法命名

| method | 含义 |
|--------|------|
| `qwen2vl_zeroshot` | 通用 VLM 零样本（默认 1 帧） |
| `minicpm_v26_zeroshot` | 通用 VLM 零样本（默认 8 帧） |
| `qwen2vl_sft_upfall` | Qwen2-VL + UPFall SFT（Phase 3） |
| `action_sft_upfall` | 仅在有 Action-Cold-Start/HumanOmni 权重时使用 |

## 帧数参数

| 参数 | 含义 |
|------|------|
| `--max-frames` | 从视频加载的最大帧数（默认 32） |
| `--input-frames` | 均匀采样后送入 VLM 的帧数（qwen 默认 1，minicpm 默认 8） |

Checkpoint 命名：`{method}_{task}_f{input_frames}_s{seed}`

## 指标（binary 主表）

Macro-F1、Fall Recall、Fall Precision、**Fall-F1**、**parse_fail_rate**

## 补充实验计划

| 实验 | 状态 |
|------|------|
| A. Qwen2-VL 多帧 SFT (8 frames) binary | ✅ 完成；8 帧低于 1 帧 |
| A′. Qwen2-VL 多帧 SFT (8 frames) 11 类 | ✅ Macro-F1 33.89±2.03（高于 1 帧 31.40） |
| B. gemini_v1 vs template_v1 binary | ✅ gemini 61.10±23.64 vs template 87.76 |
| B′. gemini_v1 11 类 SFT | ✅ 17.07±11.01（不稳定） |
| C. answer-only 消融 binary | ✅ Fall-F1 85.86 vs 87.76 |
| C′. answer-only 11 类 SFT | ✅ Macro-F1 31.25±0.99 |
| D. sanity check | ✅ blank + shuffled 已完成 |
| E. 11 类 SFT Qwen2-VL template_v1 | ✅ Macro-F1 31.40±0.81 |
| F. MiniCPM-V 11 类 SFT | ✅ Macro-F1 **53.72±3.18**（冻结视觉 + LLM LoRA，8 帧） |
