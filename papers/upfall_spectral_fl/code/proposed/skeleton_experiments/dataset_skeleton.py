"""骨架实验数据集（读取 proposed_skeleton/，与主 proposed/ 隔离）。"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset


class SkeletonDataset(Dataset):
    def __init__(self, samples, label_key="multiclass_label"):
        self.samples = samples
        self.label_key = label_key

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        imu = torch.tensor(s["imu"], dtype=torch.float32)
        sk = s["skeleton"]
        joints = torch.tensor(sk["joints"], dtype=torch.float32)
        engineered = torch.tensor(sk["engineered"], dtype=torch.float32)
        y = torch.tensor(s[self.label_key], dtype=torch.long)
        return imu, joints, engineered, y


class SkeletonDatasetWithId(SkeletonDataset):
    def __getitem__(self, idx):
        imu, joints, engineered, y = super().__getitem__(idx)
        return imu, joints, engineered, y, self.samples[idx]["event_id"]


def skeleton_collate(batch):
    imu = torch.stack([b[0] for b in batch])
    joints = torch.stack([b[1] for b in batch])
    engineered = torch.stack([b[2] for b in batch])
    y = torch.stack([b[3] for b in batch])
    return (imu, joints, engineered), y


def skeleton_collate_with_id(batch):
    imu = torch.stack([b[0] for b in batch])
    joints = torch.stack([b[1] for b in batch])
    engineered = torch.stack([b[2] for b in batch])
    y = torch.stack([b[3] for b in batch])
    event_ids = [b[4] for b in batch]
    return (imu, joints, engineered), y, event_ids
