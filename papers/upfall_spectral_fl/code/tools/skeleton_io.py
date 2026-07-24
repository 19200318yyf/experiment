"""骨架序列预处理：髋部归一化、尺度校正、插值与运动信号。"""
from __future__ import annotations

import numpy as np

from constants import ALIGN_STEPS

# MediaPipe Pose 33 关节索引
NUM_JOINTS = 33
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28
NOSE = 0

CONF_THRESHOLD = 0.3
ENGINEERED_DIM = 6


def uniform_sample_indices(n_frames: int, n_samples: int = ALIGN_STEPS) -> np.ndarray:
    if n_frames <= 0:
        return np.zeros(n_samples, dtype=int)
    if n_frames >= n_samples:
        return np.linspace(0, n_frames - 1, n_samples).astype(int)
    return np.linspace(0, n_frames - 1, n_samples).astype(int)


def _joint_center(joints: np.ndarray, left_idx: int, right_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """返回中心坐标与有效掩码。"""
    left = joints[:, left_idx, :2]
    right = joints[:, right_idx, :2]
    left_c = joints[:, left_idx, 2]
    right_c = joints[:, right_idx, 2]
    valid = (left_c >= CONF_THRESHOLD) & (right_c >= CONF_THRESHOLD)
    center = (left + right) / 2.0
    return center.astype(np.float32), valid


def interpolate_low_confidence(joints: np.ndarray, conf_threshold: float = CONF_THRESHOLD) -> tuple[np.ndarray, float]:
    """对低置信度关节做线性插值，返回插值后序列与插值帧比例。"""
    out = joints.copy()
    t, j, _ = out.shape
    interp_frames = 0
    for ji in range(j):
        conf = out[:, ji, 2]
        bad = conf < conf_threshold
        interp_frames += int(bad.sum())
        good_idx = np.where(~bad)[0]
        if good_idx.size == 0:
            continue
        if good_idx.size == 1:
            out[:, ji, :2] = out[good_idx[0], ji, :2]
            out[:, ji, 2] = conf_threshold
            continue
        for dim in range(2):
            out[:, ji, dim] = np.interp(np.arange(t), good_idx, out[good_idx, ji, dim])
        out[:, ji, 2] = np.maximum(out[:, ji, 2], conf_threshold)
    interp_ratio = float(interp_frames) / max(t * j, 1)
    return out, interp_ratio


def normalize_skeleton(joints: np.ndarray) -> np.ndarray:
    """以髋部中心为原点，按肩宽归一化坐标。"""
    out = joints.copy()
    hip_center, hip_valid = _joint_center(out, LEFT_HIP, RIGHT_HIP)
    shoulder_center, shoulder_valid = _joint_center(out, LEFT_SHOULDER, RIGHT_SHOULDER)
    left_shoulder = out[:, LEFT_SHOULDER, :2]
    right_shoulder = out[:, RIGHT_SHOULDER, :2]
    shoulder_width = np.linalg.norm(left_shoulder - right_shoulder, axis=-1)
    scale = np.where(shoulder_valid, shoulder_width, np.nan)
    scale = np.where(np.isfinite(scale) & (scale > 1e-4), scale, np.nan)
    global_scale = float(np.nanmedian(scale)) if np.any(np.isfinite(scale)) else 1.0
    global_scale = max(global_scale, 1e-4)
    for t in range(out.shape[0]):
        if hip_valid[t]:
            out[t, :, :2] -= hip_center[t]
        out[t, :, :2] /= global_scale
    return out.astype(np.float32)


def compute_velocity(joints: np.ndarray) -> np.ndarray:
    """一阶差分速度 [T, J, 2]。"""
    vel = np.zeros((joints.shape[0], joints.shape[1], 2), dtype=np.float32)
    vel[1:] = joints[1:, :, :2] - joints[:-1, :, :2]
    return vel


def valid_joint_ratio(joints: np.ndarray, conf_threshold: float = CONF_THRESHOLD) -> float:
    return float((joints[..., 2] >= conf_threshold).mean())


def extract_engineered_signals(joints: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """构造与 Belt IMU 对应的低维运动信号 [T, 6]。"""
    t = joints.shape[0]
    signals = np.zeros((t, ENGINEERED_DIM), dtype=np.float32)
    hip_center, hip_valid = _joint_center(joints, LEFT_HIP, RIGHT_HIP)
    shoulder_center, shoulder_valid = _joint_center(joints, LEFT_SHOULDER, RIGHT_SHOULDER)
    hip_vel = np.zeros((t, 2), dtype=np.float32)
    hip_vel[1:] = hip_center[1:] - hip_center[:-1]
    hip_speed = np.linalg.norm(hip_vel, axis=-1)
    hip_vertical_speed = hip_vel[:, 1]
    torso_vec = shoulder_center - hip_center
    torso_angle = np.arctan2(torso_vec[:, 0], -torso_vec[:, 1] + 1e-6)
    torso_angular_speed = np.zeros(t, dtype=np.float32)
    torso_angular_speed[1:] = torso_angle[1:] - torso_angle[:-1]
    left_knee = velocity[:, LEFT_KNEE, :]
    right_knee = velocity[:, RIGHT_KNEE, :]
    left_ankle = velocity[:, LEFT_ANKLE, :]
    right_ankle = velocity[:, RIGHT_ANKLE, :]
    knee_ankle_speed = np.linalg.norm(
        np.stack([left_knee, right_knee, left_ankle, right_ankle], axis=0), axis=-1
    ).mean(axis=0)
    shoulder_width = np.linalg.norm(
        joints[:, LEFT_SHOULDER, :2] - joints[:, RIGHT_SHOULDER, :2], axis=-1
    )
    body_scale_change = np.zeros(t, dtype=np.float32)
    body_scale_change[1:] = shoulder_width[1:] - shoulder_width[:-1]
    valid_ratio = (joints[..., 2] >= CONF_THRESHOLD).mean(axis=-1).astype(np.float32)
    signals[:, 0] = hip_speed
    signals[:, 1] = hip_vertical_speed
    signals[:, 2] = torso_angle
    signals[:, 3] = torso_angular_speed
    signals[:, 4] = body_scale_change
    signals[:, 5] = knee_ankle_speed
    # 无效帧置零，避免噪声
    frame_valid = (hip_valid & shoulder_valid).astype(np.float32)
    signals *= frame_valid[:, None]
    signals[:, 5] = np.where(frame_valid > 0, signals[:, 5], valid_ratio)
    return signals


def preprocess_pose_sequence(raw_joints: np.ndarray) -> dict[str, np.ndarray | float]:
    """完整预处理流水线。"""
    joints, interp_ratio = interpolate_low_confidence(raw_joints)
    joints = normalize_skeleton(joints)
    velocity = compute_velocity(joints)
    engineered = extract_engineered_signals(joints, velocity)
    return {
        "joints": joints.astype(np.float32),
        "velocity": velocity,
        "engineered": engineered,
        "valid_ratio": valid_joint_ratio(raw_joints),
        "interp_ratio": float(interp_ratio),
    }


def flatten_joint_features(joints: np.ndarray) -> np.ndarray:
    """关节 xy 展开为 [T, J*2]。"""
    return joints[..., :2].reshape(joints.shape[0], -1).astype(np.float32)
