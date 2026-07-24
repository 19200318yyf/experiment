# 骨架 + IMU 频域融合实验（独立轨道）

与 A/B 主轨道完全隔离：独立代码、独立数据目录、独立实验产物。

## 目录结构

```
code/
  tools/
    skeleton_io.py                  # 预处理与运动信号
    extract_skeleton_features.py    # 离线 MediaPipe 提取
    analyze_skeleton_quality.py     # 质量统计
    build_skeleton_proposed_data.py # 构建 proposed_skeleton/
  proposed/
    skeleton_experiments/           # 训练模块（仿 b_experiments）
data/
  features/skeleton_mediapipe_pose_v1/
  protocol_*/proposed_skeleton/     # 与 proposed/ 并列，不覆盖
experiments/skeleton_fusion/
  runs/                             # 训练产物
  scripts/                          # 分步脚本
  archive/                          # 日志
```

## 模型变体

| 变体 | 说明 |
|------|------|
| S0IMU | 仅 Belt IMU |
| S1SK | 仅骨架 |
| S2CAT | IMU + 骨架末端拼接（含骨架缺失 MD） |
| S3GATE | IMU 主导：z = m + gate × s |
| S4FGATE | IMU 主导 + 髋部/IMU 频域一致性调节 gate |

## 推荐执行顺序

```bash
# 第一步：提取骨架 + 质量统计 + 构建 pkl
bash experiments/skeleton_fusion/scripts/step1_extract_skeleton.sh

# 第二步：S0IMU / S1SK / S2CAT（判断骨架是否可用）
bash experiments/skeleton_fusion/scripts/step2_baselines.sh

# 第三/四步：门控与频域门控
bash experiments/skeleton_fusion/scripts/step3_4_gate.sh
```

## 单次训练示例

```bash
export PYTHONPATH="code/tools:code/proposed"
python code/proposed/skeleton_experiments/run_skeleton.py \
  --phase skeleton_fusion \
  --protocol dev \
  --variant S3GATE \
  --algorithm fedavg \
  --seed 42
```

## 判断标准（第二步）

- `S1SK` 应接近或超过 `S0IMU`
- `S2CAT` 应明显高于二者
- 若 `S1SK` 极低，先暂停频域实验，检查骨架质量报告
