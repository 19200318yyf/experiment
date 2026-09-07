"""骨架 + IMU 频域融合实验（独立于 A/B 主轨道）。

S0IMU：仅 IMU
S1SK：仅骨架
S2CAT：IMU + 骨架末端拼接
S3GATE：IMU 主导门控 z = m + gate × s
S4FGATE：IMU 主导 + 频域一致性调节门控
"""
