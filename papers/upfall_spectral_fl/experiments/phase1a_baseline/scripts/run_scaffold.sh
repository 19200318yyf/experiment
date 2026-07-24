#!/usr/bin/env bash
# Phase1B：SCAFFOLD 已暂停（训练器 v2 修复完成前不运行）
set -euo pipefail
echo "SCAFFOLD 已暂时关闭：需先完成 FedAvg 权重/BN 聚合修复并复查控制变量实现。"
echo "见 experiments/archive/INVALID_RUNS.md"
exit 1
