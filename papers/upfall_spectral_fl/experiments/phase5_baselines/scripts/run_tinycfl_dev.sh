#!/usr/bin/env bash
# 先预训练前端，再后台串行跑 TinyCFL 队列
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PHASE5="$(cd "$SCRIPT_DIR/.." && pwd)"
bash "$SCRIPT_DIR/pretrain_tinycfl_frontend.sh"
bash "$SCRIPT_DIR/launch_background.sh" "$PHASE5/jobs/queue_tinycfl_dev.txt"
