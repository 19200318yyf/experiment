"""B 系列 Modality Dropout 联邦训练（独立于 md_train.py）。"""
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
for p in (str(_CODE_DIR), str(_TOOLS_DIR), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from b_experiments.fusion_models_b import B_BASE, B_VARIANTS, build_b_model
from b_experiments.losses_b import compute_b_train_loss
from b_experiments.prototype_utils import (
    aggregate_prototype_sums,
    compute_local_prototype_sums,
    empty_prototypes,
    extract_gate_features,
)
from dataset import ProposedDataset
from fed_aggregate import fedavg_aggregate
from md_train import (
    MD_DROP_P,
    MaskedModelAdapter,
    ProposedDatasetWithId,
    build_fixed_val_mixed_mask,
    evaluate_three_val,
    md_epoch_seed,
    proposed_collate_with_id,
    sample_level_video_masks,
    selection_score,
)
from paths import EXPERIMENTS_DIR

MODEL_VERSION_B0 = "b0_a1li_md_baseline_v1"
MODEL_VERSION_B1 = "b1_video_to_imu_distill_v1"
MODEL_VERSION_B2 = "b2_distill_federated_proto_v1"
MODEL_VERSION_B2P = "b2p_proto_only_v1"

# 默认损失权重
LAMBDA_IMU = 0.3
LAMBDA_DISTILL = 0.5
LAMBDA_PROTO_IMU = 0.1
LAMBDA_PROTO_VIDEO = 0.1
LAMBDA_CROSS_MODAL = 0.2
DISTILL_TEMPERATURE = 0.07
D_HID = 128


def is_b_variant(variant: str) -> bool:
    return variant in B_VARIANTS


def _model_version(variant: str) -> str:
    base = B_BASE[variant]
    return {
        "B0": MODEL_VERSION_B0,
        "B1": MODEL_VERSION_B1,
        "B2": MODEL_VERSION_B2,
        "B2P": MODEL_VERSION_B2P,
    }[base]


def _train_mode(variant: str) -> str:
    return B_BASE[variant]


def _uses_prototypes(mode: str) -> bool:
    return mode in ("B2", "B2P")


def _local_train_b(
    model: MaskedModelAdapter,
    loader: DataLoader,
    optimizer,
    device: torch.device,
    local_epochs: int,
    drop_p: float,
    train_seed: int,
    round_idx: int,
    client_id: int | None,
    mode: str,
    global_prototypes: dict[str, torch.Tensor] | None = None,
    global_state=None,
    fedprox_mu: float = 0.0,
    loss_weights: dict | None = None,
):
    """B 系列本地训练：B0 仅融合 CE；B1/B2 增加蒸馏与原型损失。"""
    model.train()
    core = model.core
    samples = loader.dataset.samples
    weights = loss_weights or {}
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

            if mode == "B0":
                loss = F.cross_entropy(model((imu, camera), video_mask=video_mask), y)
            elif mode == "B2P":
                out = extract_gate_features(core, imu, camera, video_mask=video_mask)
                loss, _parts = compute_b_train_loss(
                    out,
                    y,
                    video_mask,
                    mode=mode,
                    lambda_proto_imu=weights.get("lambda_proto_imu", LAMBDA_PROTO_IMU),
                    lambda_proto_video=weights.get("lambda_proto_video", LAMBDA_PROTO_VIDEO),
                    lambda_cross_modal=weights.get("lambda_cross_modal", LAMBDA_CROSS_MODAL),
                    global_prototypes=global_prototypes,
                )
            else:
                out = core.forward_train(imu, camera, video_mask=video_mask)
                loss, _parts = compute_b_train_loss(
                    out,
                    y,
                    video_mask,
                    mode=mode,
                    lambda_imu=weights.get("lambda_imu", LAMBDA_IMU),
                    lambda_distill=weights.get("lambda_distill", LAMBDA_DISTILL),
                    lambda_proto_imu=weights.get("lambda_proto_imu", LAMBDA_PROTO_IMU),
                    lambda_proto_video=weights.get("lambda_proto_video", LAMBDA_PROTO_VIDEO),
                    lambda_cross_modal=weights.get("lambda_cross_modal", LAMBDA_CROSS_MODAL),
                    global_prototypes=global_prototypes,
                    distill_temperature=weights.get("distill_temperature", DISTILL_TEMPERATURE),
                )

            if fedprox_mu > 0 and global_state is not None:
                prox = sum(((p - global_state[n]) ** 2).sum() for n, p in model.named_parameters())
                loss = loss + (fedprox_mu / 2.0) * prox
            loss.backward()
            optimizer.step()


def train_b_loop(args, helpers: dict):
    """B 系列完整训练循环。"""
    load_samples = helpers["load_samples"]
    set_seed = helpers["set_seed"]
    collect_fusion_stats = helpers["collect_fusion_stats"]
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

    mode = _train_mode(args.variant)
    model_version = _model_version(args.variant)
    core = build_b_model(args.variant, num_classes).to(device)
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

    loss_weights = {
        "lambda_imu": getattr(args, "lambda_imu", LAMBDA_IMU),
        "lambda_distill": getattr(args, "lambda_distill", LAMBDA_DISTILL),
        "lambda_proto_imu": getattr(args, "lambda_proto_imu", LAMBDA_PROTO_IMU),
        "lambda_proto_video": getattr(args, "lambda_proto_video", LAMBDA_PROTO_VIDEO),
        "lambda_cross_modal": getattr(args, "lambda_cross_modal", LAMBDA_CROSS_MODAL),
        "distill_temperature": getattr(args, "distill_temperature", DISTILL_TEMPERATURE),
    }

    best_full_acc = -1.0
    best_full_state = None
    best_full_round = 0
    best_robust_score = -1.0
    best_robust_state = None
    best_robust_round = 0
    round_history: list[dict] = []

    global_prototypes = empty_prototypes(num_classes, D_HID, device) if _uses_prototypes(mode) else None

    if args.algorithm == "centralized":
        train_loader = DataLoader(
            ProposedDatasetWithId(train_samples, label_key),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=proposed_collate_with_id,
        )
        optimizer = optimizer_ctor(model)
        for r in range(rounds):
            _local_train_b(
                model, train_loader, optimizer, device, args.local_epochs,
                drop_p, args.seed, r, client_id=None, mode=mode,
                global_prototypes=global_prototypes, loss_weights=loss_weights,
            )
            if _uses_prototypes(mode):
                local_sums = compute_local_prototype_sums(
                    core, train_loader, device, num_classes, D_HID,
                    use_distill_path=(mode == "B2"),
                )
                global_prototypes = aggregate_prototype_sums([local_sums])
            three = evaluate_three_val(model, val_loader, device, mixed_masks) if use_val else {}
            rec = _round_record(r, three, args, collect_fusion_stats, model, val_loader, device)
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
            local_proto_sums = []
            for cid, _ in selected:
                local = copy.deepcopy(global_model)
                opt = optimizer_ctor(local)
                _local_train_b(
                    local, client_loaders[cid], opt, device, args.local_epochs,
                    drop_p, args.seed, r, client_id=cid, mode=mode,
                    global_prototypes=global_prototypes,
                    global_state=global_state,
                    fedprox_mu=getattr(args, "fedprox_mu", 0.0),
                    loss_weights=loss_weights,
                )
                local_models.append(local)
                if _uses_prototypes(mode):
                    local_proto_sums.append(
                        compute_local_prototype_sums(
                            local.core, client_loaders[cid], device, num_classes, D_HID,
                            use_distill_path=(mode == "B2"),
                        )
                    )
            fedavg_aggregate(global_model, local_models, sample_counts)
            if _uses_prototypes(mode) and local_proto_sums:
                global_prototypes = aggregate_prototype_sums(local_proto_sums)
            model = global_model
            three = evaluate_three_val(model, val_loader, device, mixed_masks) if use_val else {}
            rec = _round_record(r, three, args, collect_fusion_stats, model, val_loader, device)
            rec["picked_clients"] = [cid for cid, _ in selected]
            if _uses_prototypes(mode) and global_prototypes is not None:
                rec["proto_class_coverage"] = int((global_prototypes["counts"] > 0).sum().item())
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
            if not args.quiet and use_val:
                _print_round(args, r, three)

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
        "b_mode": mode,
        "loss_weights": loss_weights,
        "round_history": round_history,
    }
    config = vars(args).copy()
    config["trainer_version"] = TRAINER_VERSION
    config["model_version"] = model_version
    config["b_mode"] = mode
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    with open(run_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    if not args.quiet:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def _round_record(r, three, args, collect_fusion_stats, model, val_loader, device):
    rec = {
        "round": r + 1,
        "val_full_accuracy": three.get("val_full", {}).get("accuracy"),
        "val_missing_accuracy": three.get("val_missing", {}).get("accuracy"),
        "val_mixed_accuracy": three.get("val_mixed", {}).get("accuracy"),
        "selection_score": three.get("selection_score"),
    }
    if args.variant in B_VARIANTS:
        rec["fusion_stats"] = collect_fusion_stats(model, val_loader, device)
    return rec


def _print_round(args, r, three):
    print(
        f"[b/{args.algorithm}/{args.variant}] r{r+1} "
        f"full={three['val_full']['accuracy']:.2f} "
        f"mixed={three['val_mixed']['accuracy']:.2f} "
        f"missing={three['val_missing']['accuracy']:.2f}"
    )
