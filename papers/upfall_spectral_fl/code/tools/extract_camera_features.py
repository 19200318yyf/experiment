"""离线提取 Camera1 RGB 32 帧 MobileNetV2 特征（冻结 ImageNet）。"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision import transforms

from constants import ALIGN_STEPS
from paths import DATA_DIR, FEATURE_SPEC_VERSION, MANIFEST_DIR
from sensor_io import event_id, list_camera_frame_paths, norm_key


def get_git_commit() -> str:
    try:
        root = Path(__file__).resolve().parents[3]
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL)
        return out.decode().strip()[:12]
    except Exception:
        return "unknown"


def uniform_sample_indices(n_frames: int, n_samples: int = ALIGN_STEPS) -> np.ndarray:
    if n_frames <= 0:
        return np.zeros(n_samples, dtype=int)
    if n_frames >= n_samples:
        return np.linspace(0, n_frames - 1, n_samples).astype(int)
    idx = np.linspace(0, n_frames - 1, n_samples).astype(int)
    return idx


def build_transform():
    weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
    # torchvision 0.27+ 使用 weights.transforms()；旧版用 meta
    if hasattr(weights, "transforms") and callable(weights.transforms):
        return weights.transforms(), weights
    mean = weights.meta.get("mean", [0.485, 0.456, 0.406])
    std = weights.meta.get("std", [0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]), weights


def load_manifest_events() -> list[dict]:
    events = {}
    for fname in ["events_dev_v1.jsonl", "events_final_v1.jsonl"]:
        path = MANIFEST_DIR / fname
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                events[row["event_id"]] = row
    return list(events.values())


def extract_features(output_dir: Path, device: torch.device):
    transform, weights = build_transform()
    model = torchvision.models.mobilenet_v2(weights=weights)
    model.classifier = torch.nn.Identity()
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    model = model.to(device)

    # weights.transforms() 已含 Resize/Crop/Normalize；单帧 PIL 输入
    use_weights_transform = hasattr(weights, "transforms") and callable(weights.transforms)

    spec = {
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "weights": "MobileNet_V2_Weights.IMAGENET1K_V1",
        "resize": 256,
        "center_crop": 224,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "num_frames": ALIGN_STEPS,
        "feature_dim": 1280,
        "git_commit": get_git_commit(),
        "script": str(Path(__file__).resolve()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "feature_spec.json", "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)

    cache: dict[str, np.ndarray] = {}
    rows = load_manifest_events()
    for i, row in enumerate(rows):
        eid = row["event_id"]
        key = norm_key(row["subject"], row["activity"], row["trial"])
        paths = list_camera_frame_paths(key)
        if not paths:
            continue
        idx = uniform_sample_indices(len(paths), ALIGN_STEPS)
        feats = []
        with torch.no_grad():
            for j in idx:
                img = imageio.imread(paths[min(int(j), len(paths) - 1)])
                if img.ndim == 2:
                    img = np.stack([img, img, img], axis=-1)
                pil = Image.fromarray(img).convert("RGB")
                if use_weights_transform:
                    x = transform(pil).unsqueeze(0).to(device)
                else:
                    x = transform(pil).unsqueeze(0).to(device)
                f = model(x).squeeze(0).cpu().numpy().astype(np.float32)
                feats.append(f)
        cache[eid] = np.stack(feats, axis=0)
        if (i + 1) % 50 == 0:
            print(f"已提取 {i + 1}/{len(rows)} 事件特征")

    out_path = output_dir / "camera_features.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(cache, f)
    print(f"特征数={len(cache)} -> {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default=str(DATA_DIR / "features" / "camera_mobilenet_v2"),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    extract_features(Path(args.output_dir), torch.device(args.device))


if __name__ == "__main__":
    main()
