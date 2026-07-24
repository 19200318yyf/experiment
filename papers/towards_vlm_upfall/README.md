# Towards VLM UPFall 适配复现

独立 VLM 基线工作区，不与 `phase5_baselines` 混表。

**定位**：Inspired by Action-R1 的 UPFall-adapted VLM baseline；非 HUST-FALL / Action-R1 严格复现。详见 `docs/PROTOCOL.md`。

## 快速开始

```bash
cd /home/shaokun/FL-FD
source .venv/bin/activate
pip install -r papers/towards_vlm_upfall/requirements-vlm.txt

# Phase 0 smoke
python papers/towards_vlm_upfall/code/run_towards.py \
  --tier smoke --method qwen2vl_zeroshot --task binary --smoke

# Phase 1 zeroshot binary 全 val
python papers/towards_vlm_upfall/code/run_towards.py \
  --tier zeroshot --method qwen2vl_zeroshot --task binary

# Phase 3 SFT binary（单帧，3 seeds）
bash papers/towards_vlm_upfall/experiments/scripts/run_phase3_sft_binary.sh

# Phase 3A SFT binary（8 帧，3 seeds）
bash papers/towards_vlm_upfall/experiments/scripts/run_phase3a_sft_8frame.sh

# 汇总
python papers/towards_vlm_upfall/experiments/scripts/summarize_vlm_baselines.py

# Phase 3C answer-only 消融（单帧，3 seeds）
bash papers/towards_vlm_upfall/experiments/scripts/run_phase3c_answer_only.sh

# Phase 3B：Gemini caption SFT 二分类（对比 template_v1）
bash papers/towards_vlm_upfall/experiments/scripts/run_phase3b_gemini_sft_binary.sh

# Phase 4：11 类 SFT（单帧，3 seeds）
bash papers/towards_vlm_upfall/experiments/scripts/run_phase4_sft_11class.sh

# Phase 4 扩展：11 类消融（gemini_v1 / answer_only / 8帧 / MiniCPM）
bash papers/towards_vlm_upfall/experiments/scripts/run_phase4_extensions.sh

# Phase 4 MiniCPM SFT 单独补跑（若扩展批次中训练失败）
bash papers/towards_vlm_upfall/experiments/scripts/run_phase4_minicpm_sft.sh

# Sanity（blank + shuffled frame-event）
bash papers/towards_vlm_upfall/experiments/scripts/run_sanity_sft.sh
```

## 关键参数

- `--max-frames 32`：从视频加载帧数
- `--input-frames 8`：送入 VLM 的帧数（Qwen 默认 1，MiniCPM 默认 8）
- `--assistant-mode answer_only`：SFT 仅训练 `<answer>` 标签（消融）

## 模型下载

HuggingFace 直连失败时，可用 ModelScope 下载到本地缓存：

```bash
CACHE=papers/towards_vlm_upfall/experiments/checkpoints/hf_cache
python -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2-VL-2B-Instruct', cache_dir='$CACHE')"
python -c "from modelscope import snapshot_download; snapshot_download('OpenBMB/MiniCPM-V-2_6', cache_dir='$CACHE')"
```

代码会自动使用：
- `experiments/checkpoints/hf_cache/Qwen/Qwen2-VL-2B-Instruct`
- `experiments/checkpoints/hf_cache/OpenBMB/MiniCPM-V-2_6`

依赖版本：`transformers>=4.46,<4.47`（与 Qwen2-VL 兼容；5.x 会报错）。

## 当前主结果（binary，164 val）

| Method | Input | Fall-F1 | Fall Recall | Macro-F1 | ParseFail |
|--------|-------|--------:|------------:|---------:|----------:|
| Qwen2-VL zeroshot | 1 frame | 15.56 | 9.33 | 41.81 | 0.00 |
| MiniCPM-V zeroshot | 8 frames | 74.32 | 73.33 | 76.61 | 0.00 |
| **Qwen2-VL SFT template_v1** | **1 frame** | **87.76±0.71** | **92.44±1.66** | **88.19±0.58** | 0.00 |
| Qwen2-VL SFT template_v1 | 8 frames | 80.09±3.06 | 79.11±5.37 | 81.92±2.40 | 0.022 |

**实验 A 结论**：Qwen2-VL 在本协议下 **单帧 SFT 优于 8 帧**（Fall-F1 87.76 vs 80.09）。8 帧可能引入冗余/噪声，或 2B 模型多图 token 预算不足；**主结果仍用 1-frame SFT**。

8 帧各 seed：s42 Fall-F1 84.42 / s43 78.08 / s44 77.78。

**Sanity（1-frame SFT seed42）**：
- blank image → `non-fall`（未全判 fall）
- shuffled frame-event → Fall-F1 **43.75**（正常 **88.75**），性能大幅下降，说明模型使用了视觉信息

**实验 C**（answer-only SFT）已完成：Fall-F1 85.86±1.67（vs template_thinking 87.76±0.71）

**实验 B**（gemini_v1 caption SFT binary）：Fall-F1 61.10±23.64（不稳定，parse_fail ~28%）

### 11 类（multiclass，164 val，主指标 Macro-F1）

| Method | Input | Caption / Mode | Macro-F1 | Acc ~ | ParseFail | 状态 |
|--------|-------|----------------|----------|-------|-----------|------|
| Qwen2-VL zeroshot | 1 | — | 15.48 | 23.8 | 0 | ✅ |
| MiniCPM-V zeroshot | 8 | — | 18.77 | 22.6 | 0 | ✅ |
| **Qwen2-VL SFT template_v1** | **1** | thinking | **31.40±0.81** | **~38.2** | 0 | ✅ 主结果 |
| Qwen2-VL SFT answer_only | 1 | answer_only | 31.25±0.99 | ~39.2 | 0 | ✅ |
| Qwen2-VL SFT 8 frames | 8 | thinking | 33.89±2.03 | ~41.7 | 0.004 | ✅ |
| Qwen2-VL SFT gemini_v1 | 1 | thinking | 17.07±11.01 | ~25.0 | 0.33 | ✅ 不稳定 |
| MiniCPM-V SFT template_v1 | 8 | thinking | **53.72±3.18** | **~58** | 0 | ✅ |

**11 类结论**：
- **8 帧 SFT（33.89）略高于 1 帧（31.40）**，与二分类趋势相反；11 类细粒度任务可能受益于多帧上下文。
- **answer_only（31.25）与 template_thinking 几乎持平**，说明 CoT 模板对 11 类增益有限。
- **MiniCPM SFT（53.72）大幅优于其 zeroshot（18.77）**，且高于 Qwen SFT 主结果（31.40）；8 帧 + 冻结视觉 LoRA 对该模型更匹配。

完整表见 `experiments/summaries/vlm_baseline_table.csv`。
