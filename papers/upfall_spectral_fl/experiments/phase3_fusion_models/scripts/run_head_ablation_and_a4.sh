#!/usr/bin/env bash
# 第一步分类头消融 + 第二步 A4 冒烟（顺序执行）
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
LOG="$(cd "$DIR/../../.." && pwd)/experiments/archive/head_ablation_a4.log"

echo "=== 开始：分类头消融 + A4 冒烟 ===" | tee "$LOG"
bash "$DIR/run_head_ablation.sh" 2>&1 | tee -a "$LOG"
bash "$DIR/run_a4_smoke.sh" 2>&1 | tee -a "$LOG"
echo "=== 全部完成 ===" | tee -a "$LOG"
