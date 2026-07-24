"""跨谱线性 probe：P0(base) / P1(spectral) / P2(concat)，Trial1 训练、Trial2 验证。"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import statistics as st
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

CODE_DIR = Path(__file__).resolve().parent.parent / "proposed"
TOOLS_DIR = Path(__file__).resolve().parent
for p in (str(CODE_DIR), str(TOOLS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from constants import BATCH_SIZE, LOCAL_EPOCHS, LEARNING_RATE, MULTICLASS_ROUNDS, NUM_CLASSES_MULTICLASS
from dataset import ProposedDataset
from fusion_models import build_fusion_model
from paths import DATA_DIR, EXPERIMENTS_DIR, PROTOCOL_DEV
from run import (
    MultimodalModelAdapter,
    TRAINER_VERSION,
    MODEL_VERSION,
    evaluate_multimodal,
    load_samples,
    proposed_collate,
    set_seed,
    train_loop,
)

PROBE_PHASE = "phase3_spectral_probe"
CKPT_DIR = EXPERIMENTS_DIR / PROBE_PHASE / "checkpoints"
RANDOM_BASELINE = 100.0 / NUM_CLASSES_MULTICLASS


def ensure_checkpoint(variant: str, algorithm: str, seed: int, device: torch.device) -> Path:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = CKPT_DIR / f"{variant}_{algorithm}_s{seed}.pt"
    if ckpt.exists():
        return ckpt
    out_dir = EXPERIMENTS_DIR / PROBE_PHASE / "pretrain" / f"{variant}_{algorithm}_s{seed}"
    args = SimpleNamespace(
        phase=PROBE_PHASE,
        protocol="dev",
        task="multiclass",
        variant=variant,
        algorithm=algorithm,
        seed=seed,
        rounds=MULTICLASS_ROUNDS,
        batch_size=BATCH_SIZE,
        local_epochs=LOCAL_EPOCHS,
        lr=LEARNING_RATE,
        clients_per_round=12,
        fedprox_mu=0.01,
        output_dir=str(out_dir),
        save_checkpoint=True,
        quiet=True,
    )
    print(f"[pretrain] {variant} {algorithm} seed={seed}")
    train_loop(args)
    saved = out_dir / "best_model.pt"
    if not saved.exists():
        raise RuntimeError(f"未生成 checkpoint: {saved}")
    shutil.copy2(saved, ckpt)
    return ckpt


def load_model(variant: str, ckpt: Path, device: torch.device) -> MultimodalModelAdapter:
    core = build_fusion_model(variant, NUM_CLASSES_MULTICLASS).to(device)
    model = MultimodalModelAdapter(core)
    state = torch.load(ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def extract_arrays(model: MultimodalModelAdapter, loader: DataLoader, device: torch.device):
    bases, spectrals, labels = [], [], []
    core = model.core
    for batch_x, y in loader:
        imu, camera = batch_x[0].to(device), batch_x[1].to(device)
        if hasattr(core, "extract_probe_features"):
            b, s = core.extract_probe_features(imu, camera)
            bases.append(b.cpu().numpy())
            spectrals.append(s.cpu().numpy())
        else:
            raise RuntimeError("仅 A3 支持 probe 特征提取")
        labels.append(y.numpy())
    return (
        np.concatenate(bases, axis=0),
        np.concatenate(spectrals, axis=0),
        np.concatenate(labels, axis=0),
    )


def standardize_fit(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-6
    return mu, std, (X_train - mu) / std


def standardize_apply(X: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mu) / std


def fit_probe(X_train: np.ndarray, y_train: np.ndarray) -> LogisticRegression:
    # sklearn>=1.8 已移除 multi_class 参数，lbfgs 对多类默认 multinomial
    clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    clf.fit(X_train, y_train)
    return clf


def eval_probe(clf: LogisticRegression, X_val: np.ndarray, y_val: np.ndarray) -> dict:
    pred = clf.predict(X_val)
    return {
        "accuracy": accuracy_score(y_val, pred) * 100.0,
        "macro_f1": f1_score(y_val, pred, average="macro", zero_division=0) * 100.0,
        "predictions": pred,
    }


def run_seed(seed: int, device: torch.device) -> dict:
    train_samples = load_samples(PROTOCOL_DEV, "train")
    val_samples = load_samples(PROTOCOL_DEV, "val")
    train_loader = DataLoader(
        ProposedDataset(train_samples, "multiclass_label"),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=proposed_collate,
    )
    val_loader = DataLoader(
        ProposedDataset(val_samples, "multiclass_label"),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=proposed_collate,
    )

    a3_ckpt = ensure_checkpoint("A3", "fedavg", seed, device)
    a1_ckpt = ensure_checkpoint("A1", "fedavg", seed, device)

    a3 = load_model("A3", a3_ckpt, device)
    a1 = load_model("A1", a1_ckpt, device)

    b_tr, s_tr, y_tr = extract_arrays(a3, train_loader, device)
    b_va, s_va, y_va = extract_arrays(a3, val_loader, device)

    a1_val = evaluate_multimodal(a1, val_loader, device)
    a1_pred = []
    with torch.no_grad():
        for batch_x, y in val_loader:
            imu, camera = batch_x[0].to(device), batch_x[1].to(device)
            pred = a1((imu, camera)).argmax(1).cpu().numpy()
            a1_pred.append(pred)
    a1_pred = np.concatenate(a1_pred)

    mu_b, std_b, X0_tr = standardize_fit(b_tr)
    mu_s, std_s, X1_tr = standardize_fit(s_tr)
    X0_va = standardize_apply(b_va, mu_b, std_b)
    X1_va = standardize_apply(s_va, mu_s, std_s)

    X2_tr = np.concatenate([X0_tr, X1_tr], axis=1)
    X2_va = np.concatenate([X0_va, X1_va], axis=1)

    probes = {}
    for name, Xtr, Xva in [("P0_base", X0_tr, X0_va), ("P1_spectral", X1_tr, X1_va), ("P2_concat", X2_tr, X2_va)]:
        clf = fit_probe(Xtr, y_tr)
        ev = eval_probe(clf, Xva, y_va)
        probes[name] = {k: v for k, v in ev.items() if k != "predictions"}

        a1_wrong = a1_pred != y_va
        n_wrong = int(a1_wrong.sum())
        if n_wrong > 0:
            fixed = int((ev["predictions"][a1_wrong] == y_va[a1_wrong]).sum())
            probes[name]["a1_error_fix"] = fixed
            probes[name]["a1_error_fix_rate"] = 100.0 * fixed / n_wrong
        else:
            probes[name]["a1_error_fix"] = 0
            probes[name]["a1_error_fix_rate"] = 0.0
        probes[name]["a1_val_wrong"] = n_wrong

    return {
        "seed": seed,
        "a1_fedavg_val_acc": a1_val["accuracy"],
        "random_baseline_pct": RANDOM_BASELINE,
        "probes": probes,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = []
    for seed in args.seeds:
        print(f"\n=== probe seed={seed} ===")
        all_results.append(run_seed(seed, device))

    summary = {"trainer_version": TRAINER_VERSION, "model_version": MODEL_VERSION, "seeds": args.seeds, "per_seed": all_results}
    for probe in ["P0_base", "P1_spectral", "P2_concat"]:
        accs = [r["probes"][probe]["accuracy"] for r in all_results]
        f1s = [r["probes"][probe]["macro_f1"] for r in all_results]
        summary[f"{probe}_accuracy_mean_std"] = [float(st.mean(accs)), float(st.pstdev(accs)) if len(accs) > 1 else 0.0]
        summary[f"{probe}_macro_f1_mean_std"] = [float(st.mean(f1s)), float(st.pstdev(f1s)) if len(f1s) > 1 else 0.0]

    p0 = [r["probes"]["P0_base"]["accuracy"] for r in all_results]
    p2 = [r["probes"]["P2_concat"]["accuracy"] for r in all_results]
    summary["P2_minus_P0_per_seed"] = [p2[i] - p0[i] for i in range(len(all_results))]
    summary["P2_minus_P0_mean"] = float(st.mean(summary["P2_minus_P0_per_seed"]))

    out_dir = EXPERIMENTS_DIR / PROBE_PHASE
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "probe_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== 汇总（Val %）===")
    print(f"随机基线（11类）: {RANDOM_BASELINE:.2f}%")
    print("| Probe | Acc mean±std | F1 mean±std |")
    for probe in ["P0_base", "P1_spectral", "P2_concat"]:
        m, s = summary[f"{probe}_accuracy_mean_std"]
        fm, fs = summary[f"{probe}_macro_f1_mean_std"]
        print(f"| {probe} | {m:.2f}±{s:.2f} | {fm:.2f}±{fs:.2f} |")
    print(f"P2−P0 逐seed: {[f'{d:+.2f}' for d in summary['P2_minus_P0_per_seed']]}  mean={summary['P2_minus_P0_mean']:+.2f}")


if __name__ == "__main__":
    main()
