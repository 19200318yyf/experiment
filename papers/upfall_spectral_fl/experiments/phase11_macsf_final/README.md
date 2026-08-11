# Phase11：运动对齐复交叉频谱融合（MACSF）

本目录是独立的最终方案实验阶段。论文中的方法名统一为“运动对齐复交叉频谱融合（MACSF）”；`A4PL` 仅作为代码、配置和队列中的内部实现标识，不能出现在论文表格、图题或正文方法名中。

## 固定实现口径

- 输入：IMU `[B,140,6]` 和预先提取的视频特征 `[B,32,1280]`。
- 两个编码器输出 `[B,32,128]`；运动变化序列对齐到 32 步。
- 4 个连续片段，每段 8 步；每段执行 rFFT，默认保留 DC，复交叉频谱的实部和虚部拼接为 10 维。
- 频域描述经 `Linear(10→128)` 后直接加到对应片段的时域表示；MACSF 不使用频域投影后的 LayerNorm、RMS 对齐、β 或受控残差。
- 所有正式任务均使用 Adam、学习率 `1e-3`、本地 3 个 epoch、批大小 4、15 个客户端、每轮选择 12 个客户端、50 轮；严格未见受试者测试固定使用 round50。
- 五个种子为 42–46，汇总标准差使用样本标准差 `ddof=1`；不同折和种子不是独立受试者。

## 队列

推荐配置为 E1（参与客户端，10 次）、E2（5 折严格未见受试者，50 次）、E4（描述符消融，10 次）和 E5（8 个频域敏感性设置，40 次）。E2B 只有在云端兼容性审计失败时才补入；E6 为推理后处理，不重新训练。

```bash
python3 papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/build_phase11_queues.py
python3 papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/preflight_phase11.py
```

## 服务器运行

数据不随代码提交。将仓库同步到服务器并确认 `/home/shaokun/FL-FD/papers/upfall_spectral_fl/data/` 下的协议目录存在后：

```bash
cd /home/shaokun/FL-FD
bash papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/cloud_preflight.sh
nohup bash papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/run_phase11_all.sh \
  --repo-root /home/shaokun/FL-FD --profile recommended --gpus auto \
  --workers-per-gpu 1 --fail-fast \
  > papers/upfall_spectral_fl/experiments/phase11_macsf_final/logs/master.out 2>&1 &
echo $! > papers/upfall_spectral_fl/experiments/phase11_macsf_final/state/master.pid
```

状态、停止和断点续跑：

```bash
bash papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/phase11_status.sh
bash papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/phase11_stop.sh
bash papers/upfall_spectral_fl/experiments/phase11_macsf_final/scripts/phase11_resume.sh
```

正式结果只从 `runs/*/DONE.json`、`result.json`、逐样本预测文件和 `round50_checkpoint.pt` 读取；缺失结果不会被估计或填充。
