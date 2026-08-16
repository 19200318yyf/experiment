#!/usr/bin/env python3
"""Check regenerated FL-FD tensors still contain approximately symmetric GASF channels."""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pkl",
        required=True,
        help="train.pkl or val.pkl under the new GASF data root",
    )
    parser.add_argument("--samples", type=int, default=16)
    args = parser.parse_args()
    path = Path(args.pkl)
    with path.open("rb") as handle:
        rows = pickle.load(handle)
    if not rows:
        raise SystemExit(f"empty pkl: {path}")
    n = min(args.samples, len(rows))
    for item in rows[:n]:
        tensor = np.asarray(item["tensor"])
        if tensor.ndim != 3 or tensor.shape[0] < 2:
            raise SystemExit(f"unexpected tensor shape {tensor.shape} in {item.get('event_id')}")
        for channel, name in ((0, "acc_gasf"), (1, "ang_gasf")):
            mat = tensor[channel]
            if not np.allclose(mat, mat.T, atol=1e-4):
                raise SystemExit(
                    f"GASF {name} not symmetric: event={item.get('event_id')} "
                    f"max_abs={np.max(np.abs(mat - mat.T)):.6g}"
                )
    print(f"ok: {path} n={len(rows)} checked={n} acc/ang channels approximately symmetric")


if __name__ == "__main__":
    sys.exit(main())
