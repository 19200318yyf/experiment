"""骨架实验 Modality Dropout 联邦训练（独立于 md_train.py / md_train_b.py）。"""
from __future__ import annotations

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

_CODE_DIR = Path(__file__).resolve().parent.parent
_TOOLS_DIR = _CODE_DIR.parent / "tools"
_SK_DIR = Path(__file__).resolve().parent
for p in (str(_CODE_DIR), str(_TOOLS_DIR), str(_SK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fed_aggregate import fedavg_aggregate
from md_train import MD_DROP_P, md_epoch_seed, sample_level_video_masks, selection_score
from paths import DATA_DIR, EXPERIMENTS_DIR
from skeleton_experiments.dataset_skeleton import (
    SkeletonDatasetWithId,
    skeleton_collate_with_id,
)
from skeleton_experiments.fusion_models_skeleton import (
    S_USES_SKELETON_MASK,
    S_VARIANTS,
    SkeletonModelAdapter,
    build_skeleton_model,
)

MODEL_VERSION = "skeleton_imu_fusion_v1"


def load_skeleton_samples(protocol: str, split: str) -> list:
    path = DATA_DIR / protocol / "proposed_skeleton" / f"{split}.pkl"
    if not path.exists():
        return []
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def evaluate_skeleton_accuracy(
    model: SkeletonModelAdapter,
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
            imu, joints, engineered = batch_x[0].to(device), batch_x[1].to(device), batch_x[2].to(device)
            y = y.to(device)
            if constant_mask is not None:
                sk_mask = torch.full((len(event_ids),), constant_mask, device=device)
            else:
                sk_mask = torch.tensor(
                    [float(mask_dict[eid]) for eid in event_ids],
                    dtype=torch.float32,
                    device=device,
                )
            logits = model((imu, joints, engineered), skeleton_mask=sk_mask)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            correct += logits.argmax(1).eq(y).sum().item()
            total += y.size(0)
    return {"accuracy": 100.0 * correct / max(total, 1), "loss": loss_sum / max(total, 1), "n": total}


def evaluate_three_val_skeleton(
    model: SkeletonModelAdapter,
    val_loader: DataLoader | None,
    device: torch.device,
    mixed_masks: dict[str, float],
) -> dict:
    full = evaluate_skeleton_accuracy(model, val_loader, device, constant_mask=1.0)
    missing = evaluate_skeleton_accuracy(model, val_loader, device, constant_mask=0.0)
    mixed = evaluate_skeleton_accuracy(model, val_loader, device, mask_dict=mixed_masks)
    score = selection_score(full["accuracy"], mixed["accuracy"], missing["accuracy"])
    return {
        "val_full": full,
        "val_missing": missing,
        "val_mixed": mixed,
        "selection_score": score,
    }


def _local_train_skeleton(
    model: SkeletonModelAdapter,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    local_epochs: int,
    drop_p: float,
    train_seed: int,
    round_idx: int,
    client_id: int | None,
    use_skeleton_mask: bool,
    global_state=None,
    fedprox_mu: float = 0.0,
):
    model.train()
    samples = loader.dataset.samples
    for le in range(local_epochs):
        if use_skeleton_mask:
            event_masks = sample_level_video_masks(
                samples, drop_p, md_epoch_seed(train_seed, round_idx, client_id, le)
            )
        else:
            event_masks = {s["event_id"]: 1.0 for s in samples}
        for batch_x, y, event_ids in loader:
            imu = batch_x[0].to(device)
            joints = batch_x[1].to(device)
            engineered = batch_x[2].to(device)
            y = y.to(device)
            sk_mask = torch.tensor(
                [event_masks[eid] for eid in event_ids],
                dtype=torch.float32,
                device=device,
            )
            optimizer.zero_grad()
            loss = F.cross_entropy(model((imu, joints, engineered), skeleton_mask=sk_mask), y)
            if fedprox_mu > 0 and global_state is not None:
                prox = sum(((p - global_state[n]) ** 2).sum() for n, p in model.named_parameters())
                loss = loss + (fedprox_mu / 2.0) * prox
            loss.backward()
            optimizer.step()


def train_skeleton_loop(args, helpers: dict):
    set_seed = helpers["set_seed"]
    PROTOCOL_DEV = helpers["PROTOCOL_DEV"]
    PROTOCOL_FINAL = helpers["PROTOCOL_FINAL"]
    ALL_SUBJECTS = helpers["ALL_SUBJECTS"]
    NUM_CLASSES_MULTICLASS = helpers["NUM_CLASSES_MULTICLASS"]
    NUM_CLASSES_BINARY = helpers["NUM_CLASSES_BINARY"]
    TRAINER_VERSION = helpers["TRAINER_VERSION"]

    protocol = PROTOCOL_DEV if args.protocol == "dev" else PROTOCOL_FINAL
    label_key = "multiclass_label" if args.task == "multiclass" else "binary_label"
    num_classes = NUM_CLASSES_MULTICLASS if args.task == "multiclass" else NUM_CLASSES_BINARY
    train_samples = load_skeleton_samples(protocol, "train")
    val_samples = load_skeleton_samples(protocol, "val") if args.protocol == "dev" else []
    if not train_samples:
        raise FileNotFoundError(
            f"未找到骨架训练数据：{DATA_DIR / protocol / 'proposed_skeleton' / 'train.pkl'}\n"
            "请先运行 extract_skeleton_features.py 与 build_skeleton_proposed_data.py"
        )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_skeleton_mask = args.variant in S_USES_SKELETON_MASK
    core = build_skeleton_model(args.variant, num_classes).to(device)
    model = SkeletonModelAdapter(core)

    by_client = {i: [] for i in range(len(ALL_SUBJECTS))}
    for s in train_samples:
        by_client[s["client_id"]].append(s)
    client_loaders = []
    for cid in range(len(ALL_SUBJECTS)):
        if by_client[cid]:
            ds = SkeletonDatasetWithId(by_client[cid], label_key)
            client_loaders.append(
                DataLoader(
                    ds, batch_size=args.batch_size, shuffle=True, collate_fn=skeleton_collate_with_id
                )
            )
        else:
            client_loaders.append(None)

    val_loader = None
    if val_samples:
        val_loader = DataLoader(
            SkeletonDatasetWithId(val_samples, label_key),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=skeleton_collate_with_id,
        )
    mixed_masks = sample_level_video_masks(val_samples, MD_DROP_P, 0) if val_samples else {}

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
            SkeletonDatasetWithId(train_samples, label_key),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=skeleton_collate_with_id,
        )
        optimizer = optimizer_ctor(model)
        for r in range(rounds):
            _local_train_skeleton(
                model, train_loader, optimizer, device, args.local_epochs,
                drop_p, args.seed, r, client_id=None, use_skeleton_mask=use_skeleton_mask,
            )
            three = evaluate_three_val_skeleton(model, val_loader, device, mixed_masks) if use_val else {}
            round_history.append(_round_record(r, three))
            if use_val:
                best_full_acc, best_full_state, best_full_round, best_robust_score, best_robust_state, best_robust_round = _update_best(
                    three, model, best_full_acc, best_full_state, best_full_round,
                    best_robust_score, best_robust_state, best_robust_round, r,
                )
            if not args.quiet and use_val:
                _print_round(args, r, three)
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
                _local_train_skeleton(
                    local, client_loaders[cid], opt, device, args.local_epochs,
                    drop_p, args.seed, r, client_id=cid, use_skeleton_mask=use_skeleton_mask,
                    global_state=global_state,
                    fedprox_mu=getattr(args, "fedprox_mu", 0.0),
                )
                local_models.append(local)
            fedavg_aggregate(global_model, local_models, sample_counts)
            model = global_model
            three = evaluate_three_val_skeleton(model, val_loader, device, mixed_masks) if use_val else {}
            rec = _round_record(r, three)
            rec["picked_clients"] = [cid for cid, _ in selected]
            round_history.append(rec)
            if use_val:
                best_full_acc, best_full_state, best_full_round, best_robust_score, best_robust_state, best_robust_round = _update_best(
                    three, model, best_full_acc, best_full_state, best_full_round,
                    best_robust_score, best_robust_state, best_robust_round, r,
                )
            if not args.quiet and use_val:
                _print_round(args, r, three)

    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{stamp}_{args.phase}_{args.variant}_{args.algorithm}_s{args.seed}"
    run_dir = Path(args.output_dir or (EXPERIMENTS_DIR / args.phase / "runs" / tag))
    run_dir.mkdir(parents=True, exist_ok=True)

    if mixed_masks:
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
        "modality_dropout_p": drop_p if use_skeleton_mask else 0.0,
        "trainer_version": TRAINER_VERSION,
        "model_version": MODEL_VERSION,
        "skeleton_variant": args.variant,
        "round_history": round_history,
    }
    config = vars(args).copy()
    config["trainer_version"] = TRAINER_VERSION
    config["model_version"] = MODEL_VERSION
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if not args.quiet:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _update_best(three, model, best_full_acc, best_full_state, best_full_round,
                 best_robust_score, best_robust_state, best_robust_round, r):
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
    return best_full_acc, best_full_state, best_full_round, best_robust_score, best_robust_state, best_robust_round


def _round_record(r, three):
    return {
        "round": r + 1,
        "val_full_accuracy": three.get("val_full", {}).get("accuracy"),
        "val_missing_accuracy": three.get("val_missing", {}).get("accuracy"),
        "val_mixed_accuracy": three.get("val_mixed", {}).get("accuracy"),
        "selection_score": three.get("selection_score"),
    }


def _print_round(args, r, three):
    print(
        f"[{args.variant}] round={r + 1} "
        f"full={three['val_full']['accuracy']:.2f}% "
        f"mixed={three['val_mixed']['accuracy']:.2f}% "
        f"missing={three['val_missing']['accuracy']:.2f}% "
        f"score={three['selection_score']:.2f}"
    )
