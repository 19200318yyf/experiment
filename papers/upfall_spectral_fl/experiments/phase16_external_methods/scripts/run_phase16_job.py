#!/usr/bin/env python3
"""Execute one Phase16 external-method job."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
DATA = REPO / "papers" / "upfall_spectral_fl" / "data"
for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "flfd"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def parse_row(path: Path, job_id: str) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")]
    matches = [row for row in rows if row["job_id"] == job_id]
    if len(matches) != 1:
        raise ValueError(f"expected one row for {job_id}, found {len(matches)}")
    return matches[0]


def optional_int(value: str) -> int | None:
    text = (value or "").strip()
    return int(text) if text else None


def ensure_tinycfl_frontend(row: dict[str, str]) -> Path:
    from baselines.tinycfl.pretrain_frontend import pretrain_and_export
    from baselines.tinycfl.train_tinycfl import resolve_ckpt_paths
    if row.get("frontend_ckpt_dir"):
        ckpt_dir = PHASE / row["frontend_ckpt_dir"]
    else:
        ckpt_dir = REPO / "papers" / "upfall_spectral_fl" / "experiments" / "phase5_baselines" / "checkpoints" / "tinycfl_frontend"
    try:
        resolve_ckpt_paths(ckpt_dir, row["task"])
        return ckpt_dir
    except FileNotFoundError:
        protocol_dir = DATA / row["protocol_dir"]
        pretrain_and_export(
            protocol_dir, ckpt_dir, task=row["task"], seed=42, epochs=40,
            inner_val_trial=optional_int(row["inner_val_trial"]),
        )
        return ckpt_dir


def run(row: dict[str, str], output_dir: Path, quiet: bool) -> Path:
    method = row["method"]
    protocol_dir = DATA / row["protocol_dir"]
    seed = int(row["seed"])
    rounds = int(row["rounds"])
    inner_val = optional_int(row["inner_val_trial"])
    if method == "tinycfl_full":
        from baselines.tinycfl.train_tinycfl import run_tinycfl
        ckpt_dir = ensure_tinycfl_frontend(row)
        outcome = run_tinycfl(
            protocol_dir, "tinycfl_full", task=row["task"], seed=seed, rounds=rounds,
            batch_size=int(row["batch_size"]), local_epochs=int(row["local_epochs"]),
            lr=float(row["learning_rate"]), optimizer=row["optimizer"],
            frontend_ckpt_dir=ckpt_dir, output_dir=output_dir, quiet=quiet,
            run_profile=f"phase16_{row['job_id']}", eval_split=row["eval_split"],
            selection_metric=row["selection_metric"], inner_val_trial=inner_val,
        )
    elif method == "fedmm_attn":
        from baselines.train_protocol_fedavg import run_protocol_fedavg
        outcome = run_protocol_fedavg(
            "fedmm_attn", protocol_dir, task=row["task"], seed=seed, rounds=rounds,
            batch_size=int(row["batch_size"]), local_epochs=int(row["local_epochs"]),
            lr=float(row["learning_rate"]), clients_per_round=int(row["clients_per_round"]),
            eval_split=row["eval_split"], selection_metric=row["selection_metric"],
            inner_val_trial=inner_val, lr_schedule=row["lr_schedule"],
            warmup_rounds=int(row["warmup_rounds"]), output_dir=output_dir,
            run_profile=f"phase16_{row['job_id']}", quiet=quiet,
        )
    elif method == "mfedmc_nn":
        from baselines.mfedmc.train_mfedmc import run_mfedmc_nn
        outcome = run_mfedmc_nn(
            protocol_dir, task=row["task"], seed=seed, rounds=rounds,
            batch_size=int(row["batch_size"]), local_epochs=int(row["local_epochs"]),
            lr=float(row["learning_rate"]), clients_per_round=int(row["clients_per_round"]),
            output_dir=output_dir, quiet=quiet, eval_split=row["eval_split"],
            selection_metric=row["selection_metric"], inner_val_trial=inner_val,
            run_profile=f"phase16_{row['job_id']}",
        )
    elif method == "flfd":
        from flfd.run_protocol import run_flfd_protocol
        flfd_root = DATA / "flfd_gasf" / row["protocol_dir"]
        if not (flfd_root / "flfd" / "TS+C1" / "train.pkl").exists():
            raise FileNotFoundError(f"FL-FD GASF missing: {flfd_root}")
        outcome = run_flfd_protocol(
            flfd_root, task=row["task"], seed=seed, rounds=rounds,
            batch_size=int(row["batch_size"]), local_epochs=int(row["local_epochs"]),
            lr=float(row["learning_rate"]), eval_split=row["eval_split"],
            inner_val_trial=inner_val, output_dir=output_dir,
            run_profile=f"phase16_{row['job_id']}", quiet=quiet,
        )
    else:
        raise ValueError(method)
    run_dir = Path(outcome["run_dir"])
    payload = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    payload.update({
        "experiment_id": row["job_id"],
        "stage": row["stage"],
        "method_paper": row["method_paper"],
        "fold": int(row["fold"]),
    })
    (run_dir / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    done_path = run_dir / "DONE.json"
    done = {
        "status": "DONE",
        "job_id": row["job_id"],
        "stage": row["stage"],
        "method": row["method"],
        "seed": seed,
        "fold": int(row["fold"]),
        "best_round": payload.get("best_round"),
        "config": row,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    if done_path.exists():
        existing = json.loads(done_path.read_text(encoding="utf-8"))
        existing.update(done)
        done = existing
    done_path.write_text(json.dumps(done, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=PHASE / "runs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_dir = run(parse_row(args.queue, args.job_id), args.output_dir, args.quiet)
    print(f"DONE {run_dir}")


if __name__ == "__main__":
    main()
