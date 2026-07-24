"""评估入口（薄封装 infer）。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from vlm.infer import run_inference  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True)
    parser.add_argument("--task", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--heuristic-fallback", action="store_true")
    args = parser.parse_args()
    _, metrics, info = run_inference(
        args.method,
        args.task,
        checkpoint=args.checkpoint,
        max_samples=args.max_samples,
        allow_heuristic_fallback=args.heuristic_fallback,
    )
    print(json.dumps({"metrics": metrics, "backend": info}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
