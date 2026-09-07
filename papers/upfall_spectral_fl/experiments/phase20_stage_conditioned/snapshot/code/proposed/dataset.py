"""Proposed 多模态数据集。"""
import torch
from torch.utils.data import Dataset


class ProposedDataset(Dataset):
    def __init__(self, samples, label_key="multiclass_label"):
        self.samples = samples
        self.label_key = label_key

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        imu = torch.tensor(s["imu"], dtype=torch.float32)
        camera = torch.tensor(s["camera"], dtype=torch.float32)
        y = torch.tensor(s[self.label_key], dtype=torch.long)
        return imu, camera, y
