"""Qwen2-VL / MiniCPM-V LoRA 微调（UPFall-SFT）。"""
from __future__ import annotations

import json
import random
import tempfile
from copy import deepcopy
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from qwen_vl_utils import process_vision_info
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoProcessor, Qwen2VLForConditionalGeneration
from PIL import Image

from data.upfall_video_dataset import build_samples, load_event_frames
from data.sft_naming import (
    assistant_mode_suffix,
    caption_source_suffix,
    class_weight_suffix,
    sft_jsonl_filename,
)
from paths import CHECKPOINTS_DIR, SFT_DIR
from vlm.backends import (
    freeze_minicpm_vision,
    minicpm_bnb_config,
    patch_minicpm_peft_embed,
    resolve_hf_model_id,
)
from vlm.frame_utils import sample_vlm_frames


def _load_jsonl_rows(jsonl_path: Path) -> list[dict]:
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def compute_class_weight_table(
    jsonl_path: Path,
    task: str,
    class_weight: str | None,
) -> dict[int, float]:
    """按训练集标签计算每类 loss 权重。"""
    if not class_weight:
        return {}
    rows = _load_jsonl_rows(jsonl_path)
    labels = [int(r["label"]) for r in rows]
    if class_weight == "balanced":
        import numpy as np
        from sklearn.utils.class_weight import compute_class_weight

        classes = np.array(sorted(set(labels)))
        weights = compute_class_weight("balanced", classes=classes, y=labels)
        return {int(c): float(w) for c, w in zip(classes, weights)}
    if class_weight == "fall_focus":
        table = {i: 1.0 for i in set(labels)}
        if task == "binary":
            table[1] = 1.4
            return table
        for label in table:
            if label == 3:
                table[label] = 2.5
            elif label <= 4:
                table[label] = 1.5
        return table
    raise ValueError(f"未知 class_weight 模式: {class_weight}")


def sample_loss_weight(label: int, weight_table: dict[int, float]) -> float:
    if not weight_table:
        return 1.0
    return float(weight_table.get(int(label), 1.0))


class SFTJsonlDataset(Dataset):
    def __init__(self, jsonl_path: Path, max_frames: int = 32):
        self.rows = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                self.rows.append(json.loads(line))
        self.max_frames = max_frames
        self.sample_meta = {s["event_id"]: s for s in build_samples("train", task=self.rows[0]["task"])}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        meta = self.sample_meta[row["event_id"]]
        frames = load_event_frames(meta, max_frames=self.max_frames)
        return {
            "frames": frames,
            "user_prompt": row["user_prompt"],
            "assistant": row["assistant"],
            "event_id": row["event_id"],
            "label": int(row["label"]),
        }


def collate_single(batch):
    return batch[0]


def _to_device(obj, device):
    """递归将 batch 内张量移到目标设备。"""
    if hasattr(obj, "to"):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def _build_sft_inputs(
    processor,
    item: dict,
    tmp_dir: Path,
    input_frames: int,
) -> dict:
    """构造带 label mask 的训练 batch（与推理一致的多帧 + chat template）。"""
    selected = sample_vlm_frames(item["frames"], input_frames)
    content: list[dict] = []
    for i, frame in enumerate(selected):
        img_path = tmp_dir / f"{item['event_id']}_{i}.jpg"
        frame.save(img_path)
        content.append({"type": "image", "image": str(img_path)})
    content.append({"type": "text", "text": item["user_prompt"]})

    user_messages = [{"role": "user", "content": content}]
    full_messages = user_messages + [{"role": "assistant", "content": item["assistant"]}]

    full_text = processor.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=False
    )
    prompt_text = processor.apply_chat_template(
        user_messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(user_messages)
    full_inputs = processor(
        text=[full_text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    prompt_inputs = processor(
        text=[prompt_text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )

    labels = full_inputs.input_ids.clone()
    prompt_len = prompt_inputs.input_ids.shape[1]
    labels[:, :prompt_len] = -100
    pad_id = processor.tokenizer.pad_token_id
    if pad_id is not None:
        labels[labels == pad_id] = -100

    full_inputs["labels"] = labels
    return full_inputs


def _minicpm_msgs_from_item(item: dict, selected_frames: list[Image.Image]) -> list[dict]:
    return [
        {"role": "user", "content": list(selected_frames) + [item["user_prompt"]]},
        {"role": "assistant", "content": item["assistant"]},
    ]


def _minicpm_prompt_and_images(msgs: list[dict]) -> tuple[list[dict], list[Image.Image]]:
    """将 MiniCPM chat 消息转为带 (<image>./</image>) 占位符的消息与图像列表。"""
    copy_msgs = deepcopy(msgs)
    images: list[Image.Image] = []
    for msg in copy_msgs:
        content = msg["content"]
        if isinstance(content, str):
            content = [content]
        cur: list[str] = []
        for piece in content:
            if isinstance(piece, Image.Image):
                images.append(piece)
                cur.append("(<image>./</image>)")
            else:
                cur.append(str(piece))
        msg["content"] = "\n".join(cur)
    return copy_msgs, images


def _build_minicpm_sft_inputs(processor, item: dict, input_frames: int) -> dict:
    selected = sample_vlm_frames(item["frames"], input_frames)
    msgs = _minicpm_msgs_from_item(item, selected)
    full_msgs, images = _minicpm_prompt_and_images(msgs)
    user_msgs = [full_msgs[0]]

    full_text = processor.tokenizer.apply_chat_template(
        full_msgs, tokenize=False, add_generation_prompt=False
    )
    prompt_text = processor.tokenizer.apply_chat_template(
        user_msgs, tokenize=False, add_generation_prompt=True
    )
    full_inputs = processor(
        [full_text],
        [images],
        return_tensors="pt",
        max_length=8192,
    )
    prompt_inputs = processor(
        [prompt_text],
        [images],
        return_tensors="pt",
        max_length=8192,
    )
    labels = full_inputs["input_ids"].clone().long()
    prompt_len = prompt_inputs["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    full_inputs["labels"] = labels
    attn = full_inputs.get("attention_mask")
    if attn is not None:
        pos = attn.long().cumsum(-1) - 1
        pos = pos.masked_fill(attn == 0, 0)
        full_inputs["position_ids"] = pos
    full_inputs.pop("image_sizes", None)
    return full_inputs


def _detach_vision_hidden_states(vision_hidden_states):
    """冻结视觉塔时，预计算 vision 特征并 detach，避免视觉反向占用显存。"""
    detached = []
    for item in vision_hidden_states:
        if isinstance(item, list):
            detached.append([
                t.detach() if isinstance(t, torch.Tensor) else t for t in item
            ])
        elif isinstance(item, torch.Tensor):
            detached.append(item.detach())
        else:
            detached.append(item)
    return detached


def _train_qwen_sft(
    *,
    method: str,
    task: str,
    seed: int,
    jsonl_path: Path,
    model_id: str,
    epochs: int,
    lr: float,
    max_frames: int,
    input_frames: int,
    max_samples: int | None,
    ckpt_dir: Path,
    quiet: bool,
    class_weight: str | None = None,
) -> None:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="cuda:0" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.train()

    ds = SFTJsonlDataset(jsonl_path, max_frames=max_frames)
    if max_samples is not None:
        ds.rows = ds.rows[:max_samples]

    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate_single)
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    tmp_dir = Path(tempfile.mkdtemp(prefix="towards_sft_train_"))

    for epoch in range(epochs):
        iterator = loader if quiet else tqdm(loader, desc=f"SFT epoch {epoch+1}/{epochs}")
        for item in iterator:
            inputs = _build_sft_inputs(processor, item, tmp_dir, input_frames)
            inputs = {
                k: v.to(model.device) if hasattr(v, "to") else v
                for k, v in inputs.items()
            }
            optim.zero_grad()
            outputs = model(**inputs)
            loss = outputs.loss
            loss.backward()
            optim.step()

    model.save_pretrained(ckpt_dir)
    processor.save_pretrained(ckpt_dir)


def _cast_float_tensors_fp16(obj):
    """递归将浮点张量转为 fp16（MiniCPM 视觉输入对齐）。"""
    if isinstance(obj, torch.Tensor) and obj.is_floating_point():
        return obj.half()
    if isinstance(obj, dict):
        return {k: _cast_float_tensors_fp16(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cast_float_tensors_fp16(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cast_float_tensors_fp16(v) for v in obj)
    return obj


def _cast_minicpm_pixels_fp16(inputs: dict) -> dict:
    """MiniCPM 视觉输入与 fp16 权重对齐。"""
    return _cast_float_tensors_fp16(inputs)


def _train_minicpm_sft(
    *,
    method: str,
    task: str,
    seed: int,
    jsonl_path: Path,
    model_id: str,
    epochs: int,
    lr: float,
    max_frames: int,
    input_frames: int,
    max_samples: int | None,
    ckpt_dir: Path,
    quiet: bool,
    class_weight: str | None = None,
) -> None:
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    load_kwargs = {"trust_remote_code": True, "torch_dtype": dtype}
    if torch.cuda.is_available():
        load_kwargs["device_map"] = "cuda:0"
    model = AutoModel.from_pretrained(model_id, **load_kwargs)
    freeze_minicpm_vision(model)

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    if hasattr(model.llm, "gradient_checkpointing_enable"):
        model.llm.gradient_checkpointing_enable()
    model.llm = get_peft_model(model.llm, lora)
    patch_minicpm_peft_embed(model)
    model.train()
    model.vpm.eval()
    model.resampler.eval()

    ds = SFTJsonlDataset(jsonl_path, max_frames=max_frames)
    if max_samples is not None:
        ds.rows = ds.rows[:max_samples]

    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate_single)
    optim = torch.optim.AdamW(
        (p for p in model.llm.parameters() if p.requires_grad),
        lr=lr,
    )
    weight_table = compute_class_weight_table(jsonl_path, task, class_weight)

    for epoch in range(epochs):
        iterator = loader if quiet else tqdm(loader, desc=f"MiniCPM SFT epoch {epoch+1}/{epochs}")
        for item in iterator:
            batch = _build_minicpm_sft_inputs(processor, item, input_frames)
            inputs = dict(batch.data if hasattr(batch, "data") else batch)
            device = next(model.parameters()).device
            inputs = _to_device(inputs, device)
            inputs = _cast_minicpm_pixels_fp16(inputs)
            with torch.no_grad():
                _, vision_hidden_states = model.get_vllm_embedding(inputs)
            train_inputs = dict(inputs)
            train_inputs["vision_hidden_states"] = _detach_vision_hidden_states(
                vision_hidden_states
            )
            optim.zero_grad()
            outputs = model(data=train_inputs, labels=train_inputs["labels"])
            loss = outputs.loss * sample_loss_weight(item["label"], weight_table)
            loss.backward()
            optim.step()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    model.llm.save_pretrained(ckpt_dir)
    processor.tokenizer.save_pretrained(ckpt_dir)
    with open(ckpt_dir / "adapter_kind.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "backend": "minicpm_llm_lora",
                "quantization": "fp16",
                "vision_frozen": True,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )


def sft_checkpoint_dir(
    method: str,
    task: str,
    seed: int,
    input_frames: int,
    assistant_mode: str = "template_thinking",
    caption_source: str = "template_v1",
    output_dir: Path | None = None,
    class_weight: str | None = None,
) -> Path:
    if output_dir is not None:
        return output_dir
    cap_suffix = caption_source_suffix(caption_source)
    mode_suffix = assistant_mode_suffix(assistant_mode)
    cw_suffix = class_weight_suffix(class_weight)
    return CHECKPOINTS_DIR / (
        f"{method}_{task}{cap_suffix}{mode_suffix}{cw_suffix}_f{input_frames}_s{seed}"
    )


def train_sft(
    method: str,
    task: str,
    seed: int = 42,
    caption_source: str = "template_v1",
    assistant_mode: str = "template_thinking",
    epochs: int = 3,
    lr: float = 2e-5,
    max_frames: int = 32,
    input_frames: int = 1,
    max_samples: int | None = None,
    output_dir: Path | None = None,
    quiet: bool = False,
    class_weight: str | None = None,
) -> Path:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    jsonl_path = SFT_DIR / sft_jsonl_filename(task, caption_source, assistant_mode)
    if not jsonl_path.exists():
        from data.build_sft_jsonl import build_sft_jsonl

        build_sft_jsonl(task, caption_source=caption_source, assistant_mode=assistant_mode)

    model_id = resolve_hf_model_id(method)
    ckpt_dir = sft_checkpoint_dir(
        method,
        task,
        seed,
        input_frames,
        assistant_mode,
        caption_source,
        output_dir,
        class_weight,
    )
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_kwargs = dict(
        method=method,
        task=task,
        seed=seed,
        jsonl_path=jsonl_path,
        model_id=model_id,
        epochs=epochs,
        lr=lr,
        max_frames=max_frames,
        input_frames=input_frames,
        max_samples=max_samples,
        ckpt_dir=ckpt_dir,
        quiet=quiet,
        class_weight=class_weight,
    )
    if "minicpm" in method:
        _train_minicpm_sft(**train_kwargs)
    else:
        _train_qwen_sft(**train_kwargs)
    meta = {
        "method": method,
        "task": task,
        "seed": seed,
        "caption_source": caption_source,
        "assistant_mode": assistant_mode,
        "epochs": epochs,
        "lr": lr,
        "max_frames": max_frames,
        "input_frames": input_frames,
        "base_model": model_id,
        "class_weight": class_weight,
    }
    if class_weight:
        meta["class_weight_table"] = compute_class_weight_table(jsonl_path, task, class_weight)
    if "minicpm" in method:
        meta.update(
            {
                "quantization": "fp16",
                "vision_frozen": True,
                "train_mode": "lora_frozen_vision",
            }
        )
    with open(ckpt_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return ckpt_dir
