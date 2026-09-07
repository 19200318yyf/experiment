"""样本级视频缺失评估：加载 Linear 公平表 checkpoint，不重新训练。"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader, Dataset

CODE_DIR = Path(__file__).resolve().parent.parent / "proposed"
TOOLS_DIR = Path(__file__).resolve().parent
for p in (str(CODE_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from constants import BATCH_SIZE, NUM_CLASSES_MULTICLASS
from fusion_models import build_fusion_model
from paths import DATA_DIR, EXPERIMENTS_DIR, PROTOCOL_DEV

PHASE_CKPT_DEFAULT = "phase3_linear_fair_table"
PHASE_EVAL_DEFAULT = "phase3_video_missing"
VARIANTS_BASELINE = ("IMUL", "VIDEOL", "A0L", "A1L", "A1LI")
VARIANTS_MD = ("A0LMD", "A1LMD", "A1LIMD", "A4ILMD")
VARIANTS = VARIANTS_BASELINE + VARIANTS_MD
ALGORITHMS = ("centralized", "fedavg")
TRAIN_SEEDS = (42, 43, 44)
MISSING_RATES = (0.0, 0.2, 0.5, 1.0)
MASK_SEEDS = (0, 1, 2, 3, 4)


class ProposedEvalDataset(Dataset):
    def __init__(self, samples: list, label_key: str = "multiclass_label"):
        self.samples = samples
        self.label_key = label_key

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        imu = torch.tensor(s["imu"], dtype=torch.float32)
        camera = torch.tensor(s["camera"], dtype=torch.float32)
        y = torch.tensor(s[self.label_key], dtype=torch.long)
        return imu, camera, y, s["event_id"]


def eval_collate(batch):
    imu = torch.stack([b[0] for b in batch])
    camera = torch.stack([b[1] for b in batch])
    y = torch.stack([b[2] for b in batch])
    event_ids = [b[3] for b in batch]
    return (imu, camera), y, event_ids


class ModelAdapter(nn.Module):
    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x, video_mask: torch.Tensor | None = None):
        imu, camera = x
        return self.core(imu, camera, video_mask=video_mask)


def load_val_samples(protocol: str = PROTOCOL_DEV) -> list:
    path = DATA_DIR / protocol / "proposed" / "val.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)


def stratified_missing_event_ids(
    samples: list,
    missing_rate: float,
    mask_seed: int,
    label_key: str = "multiclass_label",
) -> set[str]:
    """按类别分层选取缺失样本的 event_id 集合。"""
    if missing_rate <= 0.0:
        return set()
    if missing_rate >= 1.0:
        return {s["event_id"] for s in samples}

    rng = np.random.default_rng(mask_seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    for i, s in enumerate(samples):
        by_label[int(s[label_key])].append(i)

    missing_indices: set[int] = set()
    for label, indices in sorted(by_label.items()):
        n = len(indices)
        k = int(round(n * missing_rate))
        if k <= 0:
            continue
        if k >= n:
            missing_indices.update(indices)
        else:
            chosen = rng.choice(indices, size=k, replace=False)
            missing_indices.update(int(x) for x in chosen)

    return {samples[i]["event_id"] for i in missing_indices}


def build_mask_record(samples: list, missing_rate: float, mask_seed: int) -> dict:
    missing_ids = stratified_missing_event_ids(samples, missing_rate, mask_seed)
    masks = {s["event_id"]: (0 if s["event_id"] in missing_ids else 1) for s in samples}
    n_missing = sum(1 for v in masks.values() if v == 0)
    return {
        "missing_rate": missing_rate,
        "mask_seed": mask_seed,
        "n_samples": len(samples),
        "n_missing": n_missing,
        "n_available": len(samples) - n_missing,
        "masks": masks,
    }


def generate_all_masks(samples: list, mask_dir: Path) -> list[dict]:
    mask_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for rate in MISSING_RATES:
        seeds = MASK_SEEDS if rate in (0.2, 0.5) else (0,)
        for ms in seeds:
            rec = build_mask_record(samples, rate, ms)
            fname = f"missing_rate_{rate:.2f}_mask_seed_{ms}.json"
            path = mask_dir / fname
            with open(path, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=2, ensure_ascii=False)
            records.append(rec)
            print(f"[mask] rate={rate:.0%} seed={ms} missing={rec['n_missing']}/{rec['n_samples']} -> {path.name}")
    return records


def load_mask(mask_dir: Path, missing_rate: float, mask_seed: int) -> dict:
    path = mask_dir / f"missing_rate_{missing_rate:.2f}_mask_seed_{mask_seed}.json"
    if not path.exists():
        raise FileNotFoundError(f"缺失 Mask 文件: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def find_checkpoint(
    phase: str,
    variant: str,
    algorithm: str,
    train_seed: int,
    ckpt_type: str = "default",
) -> Path:
    runs_dir = EXPERIMENTS_DIR / phase / "runs"
    if ckpt_type == "full":
        ckpt_name = "best_model_full.pt"
    elif ckpt_type == "robust":
        ckpt_name = "best_model_robust.pt"
    else:
        ckpt_name = "best_model.pt"
    matches = sorted(runs_dir.glob(f"*_{variant}_{algorithm}_s{train_seed}/{ckpt_name}"))
    if not matches and ckpt_type != "default":
        matches = sorted(runs_dir.glob(f"*_{variant}_{algorithm}_s{train_seed}/best_model.pt"))
    if not matches:
        raise FileNotFoundError(f"未找到 checkpoint: {phase}/{variant}/{algorithm}/s{train_seed}/{ckpt_name}")
    return matches[-1]


def _subset_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict:
    labels = list(range(num_classes))
    if len(y_true) == 0:
        return {
            "n": 0,
            "accuracy": None,
            "macro_precision": None,
            "macro_recall": None,
            "macro_f1": None,
        }
    return {
        "n": int(len(y_true)),
        "accuracy": 100.0 * accuracy_score(y_true, y_pred),
        "macro_precision": 100.0 * precision_score(
            y_true, y_pred, average="macro", zero_division=0, labels=labels
        ),
        "macro_recall": 100.0 * recall_score(
            y_true, y_pred, average="macro", zero_division=0, labels=labels
        ),
        "macro_f1": 100.0 * f1_score(
            y_true, y_pred, average="macro", zero_division=0, labels=labels
        ),
    }


def evaluate_with_mask(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    event_masks: dict[str, int],
    num_classes: int,
) -> dict:
    model.eval()
    records: list[dict] = []
    with torch.no_grad():
        for batch_x, y, event_ids in loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            y = y.to(device)
            video_mask = torch.tensor(
                [float(event_masks[eid]) for eid in event_ids],
                dtype=torch.float32,
                device=device,
            )
            logits = model((imu, camera), video_mask=video_mask)
            preds = logits.argmax(1)
            for i, eid in enumerate(event_ids):
                vm = int(event_masks[eid])
                records.append({
                    "event_id": eid,
                    "true_label": int(y[i].item()),
                    "pred_label": int(preds[i].item()),
                    "video_mask": vm,
                })

    y_all = np.array([r["true_label"] for r in records])
    p_all = np.array([r["pred_label"] for r in records])
    vm_all = np.array([r["video_mask"] for r in records])

    missing_idx = vm_all == 0
    available_idx = vm_all == 1

    return {
        "overall": _subset_metrics(y_all, p_all, num_classes),
        "missing": _subset_metrics(y_all[missing_idx], p_all[missing_idx], num_classes),
        "available": _subset_metrics(y_all[available_idx], p_all[available_idx], num_classes),
        "predictions": records,
    }


def run_single_eval(
    variant: str,
    algorithm: str,
    train_seed: int,
    missing_rate: float,
    mask_seed: int,
    mask_dir: Path,
    out_dir: Path,
    device: torch.device,
    batch_size: int,
    val_samples: list,
    phase_ckpt: str,
    ckpt_type: str = "default",
) -> dict:
    ckpt = find_checkpoint(phase_ckpt, variant, algorithm, train_seed, ckpt_type)
    mask_rec = load_mask(mask_dir, missing_rate, mask_seed)

    core = build_fusion_model(variant, NUM_CLASSES_MULTICLASS)
    model = ModelAdapter(core)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device)

    loader = DataLoader(
        ProposedEvalDataset(val_samples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=eval_collate,
    )
    metrics = evaluate_with_mask(model, loader, device, mask_rec["masks"], NUM_CLASSES_MULTICLASS)

    ckpt_tag = "" if ckpt_type == "default" else f"_{ckpt_type}"
    tag = f"{variant}_{algorithm}_ts{train_seed}{ckpt_tag}_mr{missing_rate:.2f}_ms{mask_seed}"
    run_path = out_dir / "results" / f"{tag}.json"
    run_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "variant": variant,
        "algorithm": algorithm,
        "train_seed": train_seed,
        "missing_rate": missing_rate,
        "mask_seed": mask_seed,
        "checkpoint": str(ckpt),
        "ckpt_type": ckpt_type,
        "phase_ckpt": phase_ckpt,
        "n_missing": mask_rec["n_missing"],
        "n_available": mask_rec["n_available"],
        "overall_accuracy": metrics["overall"]["accuracy"],
        "overall_macro_f1": metrics["overall"]["macro_f1"],
        "missing_accuracy": metrics["missing"]["accuracy"],
        "missing_macro_f1": metrics["missing"]["macro_f1"],
        "available_accuracy": metrics["available"]["accuracy"],
        "available_macro_f1": metrics["available"]["macro_f1"],
        "metrics": metrics,
    }
    with open(run_path, "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in payload.items() if k != "metrics"}, f, indent=2, ensure_ascii=False)

    pred_path = out_dir / "predictions" / f"{tag}.json"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    with open(pred_path, "w", encoding="utf-8") as f:
        json.dump(metrics["predictions"], f, indent=2, ensure_ascii=False)

    return payload


def build_jobs(
    variants: tuple[str, ...],
    algorithms: tuple[str, ...],
    train_seeds: tuple[int, ...],
    missing_rate: float | None = None,
    mask_seed: int | None = None,
) -> list[tuple[str, str, int, float, int]]:
    rates = (missing_rate,) if missing_rate is not None else MISSING_RATES
    jobs: list[tuple[str, str, int, float, int]] = []
    for variant in variants:
        for algorithm in algorithms:
            for train_seed in train_seeds:
                for rate in rates:
                    if mask_seed is not None and rate in (0.2, 0.5):
                        seeds = (mask_seed,)
                    elif mask_seed is not None:
                        seeds = (0,)
                    else:
                        seeds = MASK_SEEDS if rate in (0.2, 0.5) else (0,)
                    for ms in seeds:
                        jobs.append((variant, algorithm, train_seed, rate, ms))
    return jobs


def main():
    parser = argparse.ArgumentParser(description="样本级视频缺失评估")
    parser.add_argument("--generate-masks-only", action="store_true", help="仅生成固定缺失 Mask")
    parser.add_argument("--variant", choices=list(VARIANTS), default=None)
    parser.add_argument("--algorithm", choices=list(ALGORITHMS), default=None)
    parser.add_argument("--train-seed", type=int, default=None)
    parser.add_argument("--missing-rate", type=float, default=None)
    parser.add_argument("--mask-seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default=None)
    parser.add_argument("--phase-ckpt", default=PHASE_CKPT_DEFAULT)
    parser.add_argument("--phase-eval", default=None, help="评估结果输出阶段目录名")
    parser.add_argument(
        "--ckpt-type",
        choices=["default", "full", "robust"],
        default="default",
        help="MD 模型可选 full / robust checkpoint",
    )
    parser.add_argument("--variants", default=None, help="逗号分隔变体列表，默认全部基线模型")
    args = parser.parse_args()

    val_samples = load_val_samples()
    phase_eval = args.phase_eval or (
        "phase3_video_missing_md" if args.phase_ckpt == "phase3_modality_dropout" else PHASE_EVAL_DEFAULT
    )
    out_dir = EXPERIMENTS_DIR / phase_eval
    mask_dir = EXPERIMENTS_DIR / "phase3_video_missing" / "masks"

    generate_all_masks(val_samples, mask_dir)
    if args.generate_masks_only:
        return

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    if args.variants:
        variants = tuple(v.strip() for v in args.variants.split(",") if v.strip())
    elif args.variant:
        variants = (args.variant,)
    elif args.phase_ckpt == "phase3_modality_dropout":
        variants = VARIANTS_MD
    else:
        variants = VARIANTS_BASELINE
    algorithms = (args.algorithm,) if args.algorithm else ALGORITHMS
    train_seeds = (args.train_seed,) if args.train_seed is not None else TRAIN_SEEDS

    jobs = build_jobs(
        variants, algorithms, train_seeds,
        missing_rate=args.missing_rate,
        mask_seed=args.mask_seed,
    )

    total = len(jobs)
    for i, (variant, algorithm, train_seed, rate, mask_seed) in enumerate(jobs, 1):
        print(f"[{i}/{total}] {variant} {algorithm} ts={train_seed} mr={rate:.0%} ms={mask_seed}")
        run_single_eval(
            variant, algorithm, train_seed, rate, mask_seed,
            mask_dir, out_dir, device, args.batch_size, val_samples,
            args.phase_ckpt, args.ckpt_type,
        )
    print(f"=== 完成 {total} 项评估 ===")


if __name__ == "__main__":
    main()
