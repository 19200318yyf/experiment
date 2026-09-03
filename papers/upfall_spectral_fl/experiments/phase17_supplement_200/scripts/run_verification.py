#!/usr/bin/env python3
"""Quick verification items V2/V3 from the supplement checklist."""
from __future__ import annotations

import json
import math
from pathlib import Path

from common import CODE, PHASE, setup_import_paths

setup_import_paths()
from baselines.tinycfl.models_tinycfl import TinyCFLGlobal, TinyCFLModalityStack  # noqa: E402
from fusion_models import build_fusion_model  # noqa: E402


def tinycfl_trainable_and_frontend(num_classes: int = 11) -> tuple[int, int]:
    imu = TinyCFLModalityStack("imu", num_classes)
    video = TinyCFLModalityStack("video", num_classes)
    global_model = TinyCFLGlobal(num_classes)
    modules = (imu, video, global_model)
    frontend = sum(
        parameter.numel()
        for module in (imu, video)
        for parameter in module.frontend.parameters()
    )
    trainable = sum(
        parameter.numel()
        for module in modules
        for parameter in module.parameters()
        if parameter.requires_grad
    )
    return trainable, frontend


def count_params(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def main() -> None:
    macs = build_fusion_model("A4PLR", 11)
    tiny_train, tiny_frontend = tinycfl_trainable_and_frontend(11)
    macs_all = count_params(macs)
    macs_train = count_trainable(macs)
    tiny_all = tiny_train + tiny_frontend
    ratio = macs_train / tiny_train if tiny_train else math.nan
    payload = {
        "macsf_total_params": macs_all,
        "macsf_trainable_params": macs_train,
        "tinycfl_total_params": tiny_all,
        "tinycfl_trainable_params": tiny_train,
        "tinycfl_frontend_params": tiny_frontend,
        "comm_ratio_trainable": ratio,
        "comm_bytes_per_round_macsf": macs_train * 4,
        "comm_bytes_per_round_tinycfl": tiny_train * 4,
    }
    out = PHASE / "analysis" / "verification_v2_v3.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
