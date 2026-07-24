"""VLM 后端：Qwen2-VL / MiniCPM-V 推理。"""
from __future__ import annotations

from abc import ABC, abstractmethod
import json
from pathlib import Path

import torch
from PIL import Image

try:
    from paths import LOCAL_MINICPM, LOCAL_QWEN2VL
except ImportError:
    _cache = Path(__file__).resolve().parents[2] / "experiments/checkpoints/hf_cache"
    LOCAL_QWEN2VL = _cache / "Qwen" / "Qwen2-VL-2B-Instruct"
    LOCAL_MINICPM = _cache / "OpenBMB" / "MiniCPM-V-2_6"

from vlm.frame_utils import sample_vlm_frames


def patch_minicpm_peft_embed(model) -> None:
    """PEFT 包装后 llm.model 为 Qwen2ForCausalLM，补 embed_tokens 以兼容原生 forward。"""
    llm = model.llm
    inner = getattr(llm, "model", llm)
    if not hasattr(inner, "embed_tokens"):
        inner.embed_tokens = llm.get_input_embeddings()


def minicpm_bnb_config():
    """MiniCPM LLM 4-bit 量化配置（QLoRA）；视觉塔保持 fp16。"""
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        modules_to_not_convert=["vpm", "resampler"],
    )


def freeze_minicpm_vision(model) -> None:
    """冻结视觉塔，SFT 仅更新 LLM LoRA。"""
    for module in (model.vpm, model.resampler):
        module.eval()
        for param in module.parameters():
            param.requires_grad = False


def read_minicpm_adapter_kind(adapter_path: str | Path | None) -> dict:
    if not adapter_path:
        return {}
    meta_path = Path(adapter_path) / "adapter_kind.json"
    if not meta_path.is_file():
        return {}
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


def load_minicpm_model(
    model_id: str,
    *,
    adapter_path: str | None = None,
    device: str = "cuda",
    use_4bit: bool | None = None,
):
    """加载 MiniCPM-V；若带 adapter 且 meta 标记 4bit，则按 QLoRA 推理加载。"""
    from transformers import AutoModel
    from peft import PeftModel

    adapter_kind = read_minicpm_adapter_kind(adapter_path)
    if use_4bit is None:
        use_4bit = adapter_kind.get("quantization") == "4bit_nf4"

    load_kwargs: dict = {"trust_remote_code": True}
    if device.startswith("cuda"):
        load_kwargs["device_map"] = "cuda:0"
    if use_4bit:
        load_kwargs["quantization_config"] = minicpm_bnb_config()
    else:
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        load_kwargs["torch_dtype"] = dtype

    base_id = read_peft_base_model(adapter_path) if is_peft_adapter(adapter_path) else model_id
    model = AutoModel.from_pretrained(base_id, **load_kwargs)
    if is_peft_adapter(adapter_path):
        model.llm = PeftModel.from_pretrained(model.llm, adapter_path)
        patch_minicpm_peft_embed(model)
    if not device.startswith("cuda"):
        model.to(device)
    return model

MODEL_REGISTRY = {
    "qwen2vl_zeroshot": "Qwen/Qwen2-VL-2B-Instruct",
    "qwen2vl_sft_upfall": "Qwen/Qwen2-VL-2B-Instruct",
    "minicpm_v26_zeroshot": "openbmb/MiniCPM-V-2_6",
    "minicpm_sft_upfall": "openbmb/MiniCPM-V-2_6",
}


def is_peft_adapter(path: str | Path | None) -> bool:
    if not path:
        return False
    return (Path(path) / "adapter_config.json").is_file()


def read_peft_base_model(adapter_path: str | Path) -> str:
    import json

    with open(Path(adapter_path) / "adapter_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    base = cfg.get("base_model_name_or_path")
    if base and Path(base).is_dir():
        return str(base)
    if base and "qwen" in base.lower() and LOCAL_QWEN2VL.is_dir():
        return str(LOCAL_QWEN2VL)
    if base and "minicpm" in base.lower() and LOCAL_MINICPM.is_dir():
        return str(LOCAL_MINICPM)
    if base:
        return base
    raise ValueError(f"无法从 adapter 解析 base 模型: {adapter_path}")


def resolve_hf_model_id(method: str, checkpoint: str | None = None) -> str:
    if checkpoint and not is_peft_adapter(checkpoint):
        return checkpoint
    hub_id = None
    if method in MODEL_REGISTRY:
        hub_id = MODEL_REGISTRY[method]
    elif "qwen" in method:
        hub_id = MODEL_REGISTRY["qwen2vl_zeroshot"]
    elif "minicpm" in method:
        hub_id = MODEL_REGISTRY["minicpm_v26_zeroshot"]
    else:
        for prefix, model_id in MODEL_REGISTRY.items():
            if method.startswith(prefix.split("_")[0]):
                hub_id = model_id
                break
    if hub_id is None:
        raise ValueError(f"无法解析模型: {method}")
    if "qwen" in method and LOCAL_QWEN2VL.is_dir():
        return str(LOCAL_QWEN2VL)
    if "minicpm" in method and LOCAL_MINICPM.is_dir():
        return str(LOCAL_MINICPM)
    return hub_id


class VLMBackend(ABC):
    @abstractmethod
    def generate(self, frames: list[Image.Image], prompt: str) -> str:
        ...


class Qwen2VLBackend(VLMBackend):
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        max_new_tokens: int = 128,
        adapter_path: str | None = None,
        input_frames: int = 1,
    ):
        import tempfile
        from pathlib import Path

        from qwen_vl_utils import process_vision_info
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

        self._process_vision_info = process_vision_info
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.input_frames = input_frames
        self.input_frames = input_frames
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="towards_qwen2vl_"))
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

        processor_source = adapter_path if is_peft_adapter(adapter_path) else model_id
        self.processor = AutoProcessor.from_pretrained(processor_source, trust_remote_code=True)

        base_id = read_peft_base_model(adapter_path) if is_peft_adapter(adapter_path) else model_id
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            base_id,
            torch_dtype=dtype,
            device_map="cuda:0" if device.startswith("cuda") else None,
            trust_remote_code=True,
        )
        if is_peft_adapter(adapter_path):
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter_path)
        if not device.startswith("cuda"):
            self.model.to(device)
        self.model.eval()
        self.model.generation_config.do_sample = False
        for key in ("temperature", "top_p", "top_k"):
            if hasattr(self.model.generation_config, key):
                setattr(self.model.generation_config, key, None)

    def generate(self, frames: list[Image.Image], prompt: str) -> str:
        selected = sample_vlm_frames(frames, self.input_frames)
        content: list[dict] = []
        for i, frame in enumerate(selected):
            img_path = self._tmp_dir / f"frame_{id(frame)}_{i}.jpg"
            frame.save(img_path)
            content.append({"type": "image", "image": str(img_path)})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = self._process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        if self.device.startswith("cuda"):
            inputs = inputs.to("cuda:0")
        with torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, out_ids)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]


class MiniCPMVBackend(VLMBackend):
    def __init__(
        self,
        model_id: str,
        device: str = "cuda",
        max_new_tokens: int = 128,
        adapter_path: str | None = None,
        input_frames: int = 8,
    ):
        from transformers import AutoTokenizer

        self.device = device
        self.max_new_tokens = max_new_tokens
        self.input_frames = input_frames
        tok_source = adapter_path if is_peft_adapter(adapter_path) else model_id
        self.tokenizer = AutoTokenizer.from_pretrained(tok_source, trust_remote_code=True)
        self.model = load_minicpm_model(
            model_id,
            adapter_path=adapter_path,
            device=device,
        )
        self.model.eval()

    def generate(self, frames: list[Image.Image], prompt: str) -> str:
        selected = sample_vlm_frames(frames, self.input_frames)
        msgs = [{"role": "user", "content": selected + [prompt]}]
        return self.model.chat(image=None, msgs=msgs, tokenizer=self.tokenizer, max_new_tokens=self.max_new_tokens)


class HeuristicBackend(VLMBackend):
    """离线冒烟后端：基于帧差运动启发式（无需下载 VLM 权重）。"""

    def __init__(self, **_kwargs):
        pass

    def generate(self, frames: list[Image.Image], prompt: str) -> str:
        import numpy as np

        if len(frames) < 2:
            score = 0.0
        else:
            diffs = []
            for a, b in zip(frames[:-1], frames[1:]):
                aa = np.asarray(a.resize((64, 64)), dtype=np.float32)
                bb = np.asarray(b.resize((64, 64)), dtype=np.float32)
                diffs.append(float(np.mean(np.abs(aa - bb))))
            score = float(np.mean(diffs))
        # 启发式阈值：高运动倾向 fall（仅 smoke 用）
        if "activity_" in prompt.lower() or "following upfall activities" in prompt.lower():
            # multiclass：无法可靠推断，返回 activity_6 占位
            return "<answer>activity_6</answer>"
        label = "fall" if score > 8.0 else "non-fall"
        return f"<answer>{label}</answer>"


def create_backend(
    method: str,
    checkpoint: str | None = None,
    device: str | None = None,
    input_frames: int = 1,
) -> VLMBackend:
    if method == "heuristic_vlm" or method.endswith("_heuristic"):
        return HeuristicBackend()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    adapter_path = checkpoint if is_peft_adapter(checkpoint) else None
    model_id = resolve_hf_model_id(method, checkpoint=checkpoint)
    if "minicpm" in method:
        return MiniCPMVBackend(
            model_id, device=dev, adapter_path=adapter_path, input_frames=input_frames
        )
    return Qwen2VLBackend(model_id, device=dev, adapter_path=adapter_path, input_frames=input_frames)


def create_backend_with_fallback(
    method: str,
    checkpoint: str | None = None,
    device: str | None = None,
    allow_heuristic_fallback: bool = False,
    input_frames: int = 1,
) -> VLMBackend:
    if method in ("heuristic_vlm",):
        return HeuristicBackend()
    try:
        return create_backend(
            method, checkpoint=checkpoint, device=device, input_frames=input_frames
        )
    except Exception as exc:  # noqa: BLE001
        if allow_heuristic_fallback:
            return HeuristicBackend()
        raise RuntimeError(f"无法加载 VLM 后端 ({method}): {exc}") from exc
