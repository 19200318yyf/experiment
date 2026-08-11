#!/usr/bin/env python3
"""Execute one Phase11 queue row and write auditable completion metadata."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
DATA_ROOT = REPO / "papers" / "upfall_spectral_fl" / "data"
for path in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed", CODE / "revision"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from revision.unified_runner import RunnerConfig, run_unified_experiment  # noqa: E402


def hash_file(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-c", f"safe.directory={REPO}", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_row(path: Path, job_id: str) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader((line for line in handle if not line.startswith("#")), delimiter="\t")]
    matches = [row for row in rows if row["job_id"] == job_id]
    if len(matches) != 1:
        raise ValueError(f"expected one row for {job_id}, found {len(matches)}")
    return matches[0]


def run(row: dict[str, str], output_dir: Path, quiet: bool = False) -> Path:
    if row["method_internal"] not in {"A4PL", "A4PLU", "A4PLR"}:
        raise ValueError(f"unsupported Phase11 method: {row['method_internal']}")
    if row["method_paper"] != "MACSF":
        raise ValueError("Phase11 paper method must be MACSF")
    protocol_dir = DATA_ROOT / row["protocol_dir"]
    if not protocol_dir.exists():
        raise FileNotFoundError(f"protocol directory not found: {protocol_dir}")
    spectral_fft = int(row["fft_length"]) if row["fft_length"] else None
    config = RunnerConfig(
        method="fedavg",
        task=row["task"],
        variant=row["method_internal"],
        protocol_dir=str(protocol_dir),
        eval_split=row["eval_split"],
        seed=int(row["seed"]),
        rounds=int(row["rounds"]),
        batch_size=int(row["batch_size"]),
        local_epochs=int(row["local_epochs"]),
        learning_rate=float(row["learning_rate"]),
        clients_per_round=int(row["clients_per_round"]),
        optimizer=row["optimizer"],
        fedprox_mu=0.0,
        run_profile=f"phase11_{row['stage'].lower()}_{row['job_id']}",
        spectral_num_segments=int(row["num_segments"]),
        spectral_fft_length=spectral_fft,
        spectral_window=row["window"],
        spectral_keep_dc=row["keep_dc"] == "1",
        selection_metric="macro_f1" if row["task"] == "multiclass" else "accuracy",
    )
    started = datetime.now(timezone.utc).isoformat()
    result = run_unified_experiment(config, output_dir, quiet=quiet)
    run_dir = Path(result["run_dir"])
    checkpoint = run_dir / f"round{row['rounds']}_checkpoint.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"final-round checkpoint was not saved: {checkpoint}")
    result_path = run_dir / "result.json"
    result_payload = json.loads(result_path.read_text(encoding="utf-8"))
    result_payload.update({
        "experiment_id": row["job_id"],
        "stage": row["stage"],
        "method_paper": "MACSF",
        "method_internal": row["method_internal"],
        "fold": int(row["fold"]),
        "checkpoint_rule": row["checkpoint_rule"],
    })
    result_path.write_text(json.dumps(result_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    protocol_files = [protocol_dir / "proposed" / f"{split}.pkl" for split in ("train", row["eval_split"])]
    done = {
        "status": "DONE",
        "job_id": row["job_id"],
        "stage": row["stage"],
        "method_paper": row["method_paper"],
        "method_internal": row["method_internal"],
        "task": row["task"],
        "seed": int(row["seed"]),
        "fold": int(row["fold"]),
        "checkpoint_rule": row["checkpoint_rule"],
        "git_commit": git_commit(),
        "protocol_files_sha256": {str(path.relative_to(REPO)): hash_file(path) for path in protocol_files},
        "config": row,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (run_dir / "DONE.json").write_text(json.dumps(done, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=PHASE / "runs")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    run_dir = run(parse_row(args.queue, args.job_id), args.output_dir, quiet=args.quiet)
    print(f"DONE {run_dir}")


if __name__ == "__main__":
    main()
