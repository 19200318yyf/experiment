#!/usr/bin/env python3
"""Read-only Phase11 checks; data checks are opt-in for the cloud server."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

PHASE = Path(__file__).resolve().parents[1]
REPO = PHASE.parents[3]
CODE = REPO / "papers" / "upfall_spectral_fl" / "code"
DATA_ROOT = REPO / "papers" / "upfall_spectral_fl" / "data"
for path in (CODE, CODE / "baselines", CODE / "proposed", CODE / "revision"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fusion_models import build_fusion_model  # noqa: E402

QUEUE_FILES = {
    "queue_smoke.txt": 2,
    "queue_e1_participating.txt": 10,
    "queue_e2b_baseline_if_needed.txt": 0,
    "queue_e2_strict_heldout.txt": 50,
    "queue_e4_ablation.txt": 10,
    "queue_e5_sensitivity.txt": 40,
    "queue_e6_robustness.txt": 0,
    "queue_all_resolved.txt": 110,
}
HEADER = {
    "job_id", "stage", "method_internal", "method_paper", "task",
    "protocol_dir", "eval_split", "fold", "seed", "rounds", "local_epochs",
    "batch_size", "optimizer", "learning_rate", "num_clients",
    "clients_per_round", "checkpoint_rule", "num_segments", "fft_length",
    "window", "keep_dc",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_queue(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.DictReader(
            (line for line in handle if not line.startswith("#")), delimiter="\t"
        )]
    if rows and set(rows[0]) != HEADER:
        raise AssertionError(f"{path.name}: unexpected header")
    if len({row["job_id"] for row in rows}) != len(rows):
        raise AssertionError(f"{path.name}: duplicate job_id")
    for row in rows:
        if row["method_paper"] != "MACSF" or row["method_internal"] not in {"A4PL", "A4PLU", "A4PLR"}:
            raise AssertionError(f"{path.name}: invalid MACSF method mapping: {row}")
        if "A4L" in row["method_paper"]:
            raise AssertionError(f"{path.name}: internal A4L leaked into paper name")
        if row["eval_split"] == "test" and row["stage"] != "E2":
            raise AssertionError(f"{path.name}: test split outside strict held-out stage")
    return rows


def check_model_graph() -> None:
    import torch
    for task, classes in (("binary", 2), ("multiclass", 11)):
        for variant, expected_dim in (("A4PL", 10), ("A4PLU", 10), ("A4PLR", 10)):
            model = build_fusion_model(variant, classes)
            assert model.residual_mode == "plain"
            assert model.gate_core.raw_beta is None
            assert model.gate_core.spectral_norm is None
            assert model.spectral_descriptor_dim == expected_dim
            imu = torch.randn(2, 140, 6)
            camera = torch.randn(2, 32, 1280)
            with torch.no_grad():
                output = model(imu, camera)
            assert tuple(output.shape) == (2, classes)
        drop_dc = build_fusion_model("A4PL", classes, spectral_options={"spectral_keep_dc": False})
        assert drop_dc.spectral_descriptor_dim == 8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-data", action="store_true")
    parser.add_argument("--write-manifests", action="store_true")
    args = parser.parse_args()
    for name, expected in QUEUE_FILES.items():
        rows = read_queue(PHASE / "jobs" / name)
        if len(rows) != expected:
            raise AssertionError(f"{name}: expected {expected}, found {len(rows)}")
        print(f"queue ok: {name} ({len(rows)})")
        if args.require_data:
            for row in rows:
                data_dir = DATA_ROOT / row["protocol_dir"] / "proposed"
                for split in ("train", row["eval_split"]):
                    data_path = data_dir / f"{split}.pkl"
                    if not data_path.exists() or data_path.stat().st_size == 0:
                        raise FileNotFoundError(data_path)
    check_model_graph()
    print("model graph ok: MACSF binary/multiclass, DC sensitivity")
    if args.write_manifests:
        manifest = PHASE / "manifests"
        manifest.mkdir(parents=True, exist_ok=True)
        git = "unknown"
        try:
            git = subprocess.check_output(["git", "-c", f"safe.directory={REPO}", "rev-parse", "HEAD"], cwd=REPO, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
        environment = {
            "python": sys.version,
            "platform": platform.platform(),
            "git_commit_at_preflight": git,
            "phase": "phase11_macsf_final",
        }
        (manifest / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
        provenance = {
            "method_paper": "MACSF",
            "method_internal": "A4PL",
            "code_files": [str(CODE / "proposed" / "fusion_models.py"), str(CODE / "revision" / "unified_runner.py")],
            "code_sha256": {str(path.relative_to(REPO)): sha256(path) for path in (
                CODE / "proposed" / "fusion_models.py", CODE / "revision" / "unified_runner.py"
            )},
        }
        (manifest / "code_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        print(f"wrote manifests: {manifest}")
    print("Phase11 preflight ok (formal training was not started)")


if __name__ == "__main__":
    main()
