#!/usr/bin/env bash
# 为 phase5 已有 run 目录追加 _r5mlp_v2fp 后缀，并在 run_config 写入 run_profile
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
RUNS_DIR="$(cd "$SCRIPT_DIR/../runs" && pwd)"
PROFILE="r5mlp_v2fp"
SUFFIX="_${PROFILE}"

cd "$RUNS_DIR"
count=0
for d in */; do
  name="${d%/}"
  [[ "$name" == *"$SUFFIX" ]] && continue
  [[ "$name" == *"_r50lin_devv1" ]] && continue
  new_name="${name}${SUFFIX}"
  if [[ -e "$new_name" ]]; then
    echo "跳过（目标已存在）: $name -> $new_name"
    continue
  fi
  mv "$name" "$new_name"
  cfg="$new_name/run_config.json"
  if [[ -f "$cfg" ]]; then
    python3 - <<PY
import json
from pathlib import Path
p = Path("$cfg")
cfg = json.loads(p.read_text(encoding="utf-8"))
cfg["run_profile"] = "$PROFILE"
cfg.setdefault("eval_protocol", "participating_v2fp")
p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
PY
  fi
  echo "重命名: $name -> $new_name"
  count=$((count + 1))
done
echo "共重命名 $count 个 run 目录"
