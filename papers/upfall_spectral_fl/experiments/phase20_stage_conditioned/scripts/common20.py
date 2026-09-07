import json
import os
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import sys

PHASE = Path(__file__).resolve().parents[1]
ROOT = PHASE.parents[3]
DATA = ROOT / "papers/upfall_spectral_fl/data"
CODE = PHASE / "snapshot/code"
for p in (CODE, CODE / "tools", CODE / "baselines", CODE / "proposed"):
    sys.path.insert(0, str(p))

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
                   + "\n", encoding="utf-8")
    os.replace(tmp, path)

def event(kind, **info):
    payload = {"time": now(), "event": kind, **info}
    import fcntl
    with (PHASE / "events.jsonl").open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n")
    with (PHASE / "RUN_LOG.md").open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(f"\n- {payload['time']} [{kind}] " +
                json.dumps(info, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(payload, ensure_ascii=False), flush=True)

def verify_snapshot():
    report = json.loads((PHASE / "snapshot_manifest.json").read_text())
    for rel, expected in report["files"].items():
        if sha(PHASE / rel) != expected:
            raise RuntimeError(f"Frozen code/queue changed: {rel}")
    return sha(PHASE / "snapshot_manifest.json")

def config(row, runner):
    return runner.RunnerConfig(
        method="fedavg", task="multiclass", variant=row["variant"],
        protocol_dir=str(DATA / row["protocol"]), eval_split=row["eval_split"],
        seed=row["seed"], rounds=row["rounds"], batch_size=4, local_epochs=3,
        learning_rate=5e-4, clients_per_round=12, optimizer="adam",
        fedprox_mu=0.0, run_profile=row["job_id"], spectral_num_segments=4,
        spectral_fft_length=8, spectral_window="rectangular", spectral_keep_dc=True,
        selection_metric="macro_f1", require_disjoint_clients=row["protocol_tag"]=="P2",
        lr_schedule="cosine", warmup_rounds=5, min_learning_rate=1e-5,
        weight_decay=0.0, spectral_zero_init=False,
        spectral_alpha_warmup_rounds=0, spectral_learnable_alpha=False,
        spectral_lr_mult=1.0, inner_val_trial=None if row["protocol_tag"]=="P1" else 2)
