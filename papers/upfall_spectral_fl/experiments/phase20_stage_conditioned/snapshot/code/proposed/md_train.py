"""Modality Dropout 训练逻辑（A0LMD / A1LMD / A1LIMD）。"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from dataset import ProposedDataset
from fed_aggregate import compute_client_update_norms, fedavg_aggregate
from fusion_models import build_fusion_model
from paths import EXPERIMENTS_DIR

MD_VARIANTS = frozenset({"A0LMD", "A1LMD", "A1LIMD", "A4ILMD"})
MD_BASE = {"A0LMD": "A0L", "A1LMD": "A1L", "A1LIMD": "A1LI", "A4ILMD": "A4IL"}
MD_DROP_P = 0.3
GATE_MD_VARIANTS = frozenset({"A1LMD", "A1LIMD", "A4ILMD"})

MODEL_VERSION = "modality_dropout_v1_linear_p03"
MODEL_VERSION_A4IL = "a4il_md_v2_mask_corrected"


def is_md_variant(variant: str) -> bool:
    return variant in MD_VARIANTS


def proposed_collate_with_id(batch):
    imu = torch.stack([b[0] for b in batch])
    camera = torch.stack([b[1] for b in batch])
    y = torch.stack([b[2] for b in batch])
    event_ids = [b[3] for b in batch]
    return (imu, camera), y, event_ids


class ProposedDatasetWithId(ProposedDataset):
    def __getitem__(self, idx):
        s = self.samples[idx]
        imu = torch.tensor(s["imu"], dtype=torch.float32)
        camera = torch.tensor(s["camera"], dtype=torch.float32)
        y = torch.tensor(s[self.label_key], dtype=torch.long)
        return imu, camera, y, s["event_id"]


class MaskedModelAdapter(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, x, video_mask: torch.Tensor | None = None):
        imu, camera = x
        return self.core(imu, camera, video_mask=video_mask)


def md_epoch_seed(train_seed: int, round_idx: int, client_id: int | None, local_epoch: int) -> int:
    seed = train_seed * 1_000_000 + (round_idx + 1) * 10_000 + local_epoch
    if client_id is not None:
        seed += client_id * 100
    return seed


def sample_level_video_masks(samples: list, drop_p: float, seed: int) -> dict[str, float]:
    """按样本选取约 drop_p 比例屏蔽整个视频模态。"""
    rng = np.random.default_rng(seed)
    n = len(samples)
    k = int(round(n * drop_p))
    k = min(max(k, 0), n)
    if k == 0:
        missing_idx: set[int] = set()
    else:
        missing_idx = set(int(i) for i in rng.choice(n, size=k, replace=False))
    return {samples[i]["event_id"]: (0.0 if i in missing_idx else 1.0) for i in range(n)}


def build_fixed_val_mixed_mask(val_samples: list, drop_p: float = MD_DROP_P, mask_seed: int = 0) -> dict[str, float]:
    return sample_level_video_masks(val_samples, drop_p, mask_seed)


def selection_score(full_acc: float, mixed_acc: float, missing_acc: float) -> float:
    return 0.5 * full_acc + 0.3 * mixed_acc + 0.2 * missing_acc


def evaluate_masked_accuracy(
    model: MaskedModelAdapter,
    loader: DataLoader | None,
    device: torch.device,
    mask_dict: dict[str, float] | None = None,
    constant_mask: float | None = None,
) -> dict:
    if loader is None:
        return {"accuracy": 0.0, "loss": 0.0, "n": 0}
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.no_grad():
        for batch_x, y, event_ids in loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            y = y.to(device)
            if constant_mask is not None:
                video_mask = torch.full((len(event_ids),), constant_mask, device=device)
            else:
                video_mask = torch.tensor(
                    [float(mask_dict[eid]) for eid in event_ids],
                    dtype=torch.float32,
                    device=device,
                )
            logits = model((imu, camera), video_mask=video_mask)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += logits.argmax(1).eq(y).sum().item()
            total += y.size(0)
    return {"accuracy": 100.0 * correct / max(total, 1), "loss": loss_sum / max(total, 1), "n": total}


def evaluate_three_val(
    model: MaskedModelAdapter,
    val_loader: DataLoader | None,
    device: torch.device,
    mixed_masks: dict[str, float],
) -> dict:
    full = evaluate_masked_accuracy(model, val_loader, device, constant_mask=1.0)
    missing = evaluate_masked_accuracy(model, val_loader, device, constant_mask=0.0)
    mixed = evaluate_masked_accuracy(model, val_loader, device, mask_dict=mixed_masks)
    score = selection_score(full["accuracy"], mixed["accuracy"], missing["accuracy"])
    return {
        "val_full": full,
        "val_missing": missing,
        "val_mixed": mixed,
        "selection_score": score,
    }


def _local_train_md(
    model: MaskedModelAdapter,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    local_epochs: int,
    drop_p: float,
    train_seed: int,
    round_idx: int,
    client_id: int | None,
    global_state=None,
    fedprox_mu: float = 0.0,
):
    model.train()
    samples = loader.dataset.samples
    for le in range(local_epochs):
        event_masks = sample_level_video_masks(
            samples, drop_p, md_epoch_seed(train_seed, round_idx, client_id, le)
        )
        for batch_x, y, event_ids in loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            y = y.to(device)
            video_mask = torch.tensor(
                [event_masks[eid] for eid in event_ids],
                dtype=torch.float32,
                device=device,
            )
            optimizer.zero_grad()
            loss = F.cross_entropy(model((imu, camera), video_mask=video_mask), y)
            if fedprox_mu > 0 and global_state is not None:
                prox = sum(((p - global_state[n]) ** 2).sum() for n, p in model.named_parameters())
                loss = loss + (fedprox_mu / 2.0) * prox
            loss.backward()
            optimizer.step()


def train_md_loop(args, helpers: dict):
    """helpers 来自 run.py：load_samples, set_seed, collect_fusion_stats 等。"""
    load_samples = helpers["load_samples"]
    set_seed = helpers["set_seed"]
    collect_fusion_stats = helpers["collect_fusion_stats"]
    collect_spectral_params = helpers["collect_spectral_params"]
    collect_spectral_grads = helpers["collect_spectral_grads"]
    PROTOCOL_DEV = helpers["PROTOCOL_DEV"]
    PROTOCOL_FINAL = helpers["PROTOCOL_FINAL"]
    ALL_SUBJECTS = helpers["ALL_SUBJECTS"]
    NUM_CLASSES_MULTICLASS = helpers["NUM_CLASSES_MULTICLASS"]
    NUM_CLASSES_BINARY = helpers["NUM_CLASSES_BINARY"]
    TRAINER_VERSION = helpers["TRAINER_VERSION"]

    protocol = PROTOCOL_DEV if args.protocol == "dev" else PROTOCOL_FINAL
    label_key = "multiclass_label" if args.task == "multiclass" else "binary_label"
    num_classes = NUM_CLASSES_MULTICLASS if args.task == "multiclass" else NUM_CLASSES_BINARY
    train_samples = load_samples(protocol, "train")
    val_samples = load_samples(protocol, "val") if args.protocol == "dev" else []
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    base_variant = MD_BASE[args.variant]
    model_version = MODEL_VERSION_A4IL if args.variant == "A4ILMD" else MODEL_VERSION
    core = build_fusion_model(base_variant, num_classes).to(device)
    model = MaskedModelAdapter(core)

    by_client = {i: [] for i in range(len(ALL_SUBJECTS))}
    for s in train_samples:
        by_client[s["client_id"]].append(s)
    client_loaders = []
    for cid in range(len(ALL_SUBJECTS)):
        if by_client[cid]:
            ds = ProposedDatasetWithId(by_client[cid], label_key)
            client_loaders.append(
                DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=proposed_collate_with_id)
            )
        else:
            client_loaders.append(None)

    val_loader = None
    if val_samples:
        val_loader = DataLoader(
            ProposedDatasetWithId(val_samples, label_key),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=proposed_collate_with_id,
        )
    mixed_masks = build_fixed_val_mixed_mask(val_samples, MD_DROP_P, mask_seed=0)

    rounds = args.rounds
    optimizer_ctor = lambda m: torch.optim.Adam(m.parameters(), lr=args.lr)
    use_val = val_loader is not None
    drop_p = args.modality_dropout_p if args.modality_dropout_p is not None else MD_DROP_P

    best_full_acc = -1.0
    best_full_state = None
    best_full_round = 0
    best_robust_score = -1.0
    best_robust_state = None
    best_robust_round = 0
    round_history: list[dict] = []

    if args.algorithm == "centralized":
        train_loader = DataLoader(
            ProposedDatasetWithId(train_samples, label_key),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=proposed_collate_with_id,
        )
        optimizer = optimizer_ctor(model)
        for r in range(rounds):
            _local_train_md(
                model, train_loader, optimizer, device, args.local_epochs,
                drop_p, args.seed, r, client_id=None,
            )
            three = evaluate_three_val(model, val_loader, device, mixed_masks) if use_val else {}
            rec = {
                "round": r + 1,
                "val_full_accuracy": three.get("val_full", {}).get("accuracy"),
                "val_missing_accuracy": three.get("val_missing", {}).get("accuracy"),
                "val_mixed_accuracy": three.get("val_mixed", {}).get("accuracy"),
                "selection_score": three.get("selection_score"),
            }
            if args.variant in GATE_MD_VARIANTS:
                rec["fusion_stats"] = collect_fusion_stats(model, val_loader, device)
            round_history.append(rec)
            if use_val:
                vf = three["val_full"]["accuracy"]
                rs = three["selection_score"]
                if vf > best_full_acc:
                    best_full_acc = vf
                    best_full_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_full_round = r + 1
                if rs > best_robust_score:
                    best_robust_score = rs
                    best_robust_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_robust_round = r + 1
                if not args.quiet:
                    print(
                        f"[md/{args.variant}] r{r+1} full={vf:.2f} "
                        f"mixed={three['val_mixed']['accuracy']:.2f} "
                        f"missing={three['val_missing']['accuracy']:.2f}"
                    )
    else:
        active = [i for i, ld in enumerate(client_loaders) if ld is not None]
        global_model = copy.deepcopy(model)
        for r in range(rounds):
            picked = random.sample(active, min(args.clients_per_round, len(active)))
            selected = [(cid, len(client_loaders[cid].dataset)) for cid in picked]
            sample_counts = [ns for _, ns in selected]
            global_state = {n: p.detach().clone() for n, p in global_model.named_parameters()}
            local_models = []
            for cid, _ in selected:
                local = copy.deepcopy(global_model)
                opt = optimizer_ctor(local)
                _local_train_md(
                    local, client_loaders[cid], opt, device, args.local_epochs,
                    drop_p, args.seed, r, client_id=cid,
                )
                local_models.append(local)
            fedavg_aggregate(global_model, local_models, sample_counts)
            model = global_model
            three = evaluate_three_val(model, val_loader, device, mixed_masks) if use_val else {}
            rec = {
                "round": r + 1,
                "val_full_accuracy": three.get("val_full", {}).get("accuracy"),
                "val_missing_accuracy": three.get("val_missing", {}).get("accuracy"),
                "val_mixed_accuracy": three.get("val_mixed", {}).get("accuracy"),
                "selection_score": three.get("selection_score"),
                "picked_clients": [cid for cid, _ in selected],
            }
            round_history.append(rec)
            if use_val:
                vf = three["val_full"]["accuracy"]
                rs = three["selection_score"]
                if vf > best_full_acc:
                    best_full_acc = vf
                    best_full_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_full_round = r + 1
                if rs > best_robust_score:
                    best_robust_score = rs
                    best_robust_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                    best_robust_round = r + 1
                if not args.quiet:
                    print(
                        f"[md/{args.algorithm}/{args.variant}] r{r+1} full={vf:.2f} "
                        f"mixed={three['val_mixed']['accuracy']:.2f} "
                        f"missing={three['val_missing']['accuracy']:.2f}"
                    )

    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_{args.phase}_{args.variant}_{args.algorithm}_s{args.seed}"
    run_dir = Path(args.output_dir or (EXPERIMENTS_DIR / args.phase / "runs" / tag))
    run_dir.mkdir(parents=True, exist_ok=True)

    with open(run_dir / "val_mixed_mask.json", "w", encoding="utf-8") as f:
        json.dump({"drop_p": MD_DROP_P, "mask_seed": 0, "masks": mixed_masks}, f, indent=2, ensure_ascii=False)

    if best_full_state is not None:
        torch.save(best_full_state, run_dir / "best_model_full.pt")
        torch.save(best_full_state, run_dir / "best_model.pt")
    if best_robust_state is not None:
        torch.save(best_robust_state, run_dir / "best_model_robust.pt")

    result = {
        "best_val_full_acc": best_full_acc if use_val else None,
        "best_val_full_round": best_full_round,
        "best_val_robust_score": best_robust_score if use_val else None,
        "best_val_robust_round": best_robust_round,
        "modality_dropout_p": drop_p,
        "trainer_version": TRAINER_VERSION,
        "model_version": model_version,
        "round_history": round_history,
    }
    config = vars(args).copy()
    config["trainer_version"] = TRAINER_VERSION
    config["model_version"] = model_version
    config["base_variant"] = base_variant
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if not args.quiet:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return result
