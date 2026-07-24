#!/usr/bin/env bash
# Towards VLM 串行队列：TIER METHOD TASK [SEED]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
FLFD="$(cd "$ROOT/../../.." && pwd)"
PY="${FLFD}/.venv/bin/python"
RUN="${ROOT}/code/run_towards.py"
QUEUE="${1:?用法: run_queue.sh <queue.txt>}"

while read -r tier method task seed extra; do
  [[ -z "${tier:-}" || "${tier:0:1}" == "#" ]] && continue
  args=(--tier "$tier" --method "$method" --task "$task")
  if [[ "$tier" == "adapted_sft" ]]; then
    args+=(--train --seed "${seed:-42}")
  fi
  if [[ "$tier" == "smoke" || "$method" == *smoke* ]]; then
    args+=(--smoke)
  fi
  echo ">>> ${args[*]}"
  "$PY" "$RUN" "${args[@]}"
done < "$QUEUE"
