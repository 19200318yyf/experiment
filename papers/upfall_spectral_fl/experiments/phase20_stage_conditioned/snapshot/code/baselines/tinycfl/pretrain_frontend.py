"""单模态前端预训练并导出 checkpoint。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

CODE = Path(__file__).resolve().parents[2]
TOOLS = CODE / "tools"
for p in (str(CODE), str(TOOLS), str(CODE / "baselines")):
    if p not in sys.path:
        sys.path.insert(0, p)

from baselines.encoders import IMUEncoder, VideoEncoder  # noqa: E402
from baselines.protocol_utils import split_inner_val  # noqa: E402
from baselines.train_federated import V2Dataset, collate, evaluate, load_v2_samples, set_seed  # noqa: E402
from paths import DATA_DIR, PHASE5_DIR, PROTOCOL_DEV_V2  # noqa: E402


class SingleModalModel(nn.Module):
    def __init__(self, modality: str, num_classes: int = 2, d_hid: int = 128):
        super().__init__()
        self.modality = modality
        self.encoder = IMUEncoder(d_hid) if modality == "imu" else VideoEncoder(d_hid)
        self.head = nn.Linear(d_hid, num_classes)

    def forward(self, imu, camera):
        x = imu if self.modality == "imu" else camera
        return self.head(self.encoder.encode_vector(x))


def pretrain_and_export(
    protocol_dir: Path,
    ckpt_dir: Path,
    *,
    task: str = "binary",
    seed: int = 42,
    epochs: int = 40,
    batch_size: int = 4,
    lr: float = 0.001,
    inner_val_trial: int | None = None,
) -> dict:
    from baselines.common.task_config import resolve_task

    cfg = resolve_task(task)
    num_classes = cfg["num_classes"]
    label_key = cfg["label_key"]
    label_meta = {k: v for k, v in cfg.items() if k != "num_classes"}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_samples = load_v2_samples(protocol_dir, "train")
    val_samples = load_v2_samples(protocol_dir, "val")
    if inner_val_trial is not None:
        train_samples, val_samples = split_inner_val(train_samples, int(inner_val_trial))
    train_loader = DataLoader(V2Dataset(train_samples, label_key), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(V2Dataset(val_samples, label_key), batch_size=batch_size, collate_fn=collate) if val_samples else None

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"task": task, "seed": seed, "protocol_dir": str(protocol_dir), "modalities": {}}

    for mod in ("imu", "video"):
        model = SingleModalModel(mod, num_classes=num_classes).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        best_metric, best_enc = -1.0, None
        metric_key = "macro_f1" if task == "multiclass" else "accuracy"
        for ep in range(epochs):
            model.train()
            for imu, camera, y in train_loader:
                imu, camera, y = imu.to(device), camera.to(device), y.to(device)
                opt.zero_grad()
                F.cross_entropy(model(imu, camera), y).backward()
                opt.step()
            if val_loader:
                vm = evaluate(model, val_loader, device, num_classes, label_meta)
                score = vm.get(metric_key, vm.get("accuracy", 0.0))
                if score > best_metric:
                    best_metric = score
                    best_enc = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
            print(f"[pretrain {mod}] epoch {ep+1}/{epochs} val_{metric_key}={best_metric:.2f}")

        if best_enc is None:
            best_enc = {k: v.cpu() for k, v in model.encoder.state_dict().items()}
        fname = f"{mod}_encoder_{task}_dev_s{seed}.pt"
        path = ckpt_dir / fname
        torch.save(best_enc, path)
        manifest["modalities"][mod] = {
            "checkpoint": str(path),
            f"best_val_{metric_key}": best_metric,
        }
        print(f"[pretrain] 已保存 {path}")

    manifest_path = ckpt_dir / "manifest.json"
    merged = {}
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            merged = json.load(f)
    merged[task] = manifest
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-dir", default=str(DATA_DIR / PROTOCOL_DEV_V2))
    parser.add_argument("--ckpt-dir", default=str(PHASE5_DIR / "checkpoints" / "tinycfl_frontend"))
    parser.add_argument("--task", default="binary")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--inner-val-trial", type=int, default=None)
    args = parser.parse_args()
    pretrain_and_export(
        Path(args.protocol_dir), Path(args.ckpt_dir), task=args.task, seed=args.seed,
        epochs=args.epochs, inner_val_trial=args.inner_val_trial,
    )


if __name__ == "__main__":
    main()
