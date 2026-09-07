"""FL-FD 图像 CNN 模型（Belt-only 主实验，默认 BatchNorm）。"""
import torch
from torch import nn
from torch.utils.data import Dataset


class ImageDataset(Dataset):
    def __init__(self, samples, label_key="multiclass_label"):
        self.samples = samples
        self.label_key = label_key

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        x = torch.tensor(s["tensor"], dtype=torch.float32)
        if self.label_key == "binary_label":
            y_val = s.get("binary_label_v2", s["binary_label"])
        else:
            y_val = s[self.label_key]
        y = torch.tensor(y_val, dtype=torch.long)
        return x, y


def make_norm(num_channels: int, norm_type: str = "batchnorm") -> nn.Module:
    if norm_type == "groupnorm":
        groups = 1 if num_channels < 6 else 3
        return nn.GroupNorm(groups, num_channels)
    return nn.BatchNorm2d(num_channels)


class FLFDCNN(nn.Module):
    """3 层 CNN：输入 3×70×70。"""

    def __init__(self, num_classes: int = 11, norm_type: str = "batchnorm"):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, kernel_size=3, stride=1)
        self.activation1 = nn.Softsign()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout2d(p=0.2)
        self.bn1 = make_norm(3, norm_type)

        self.conv2 = nn.Conv2d(3, 6, kernel_size=3, stride=1)
        self.activation2 = nn.Softsign()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout2d(p=0.2)
        self.bn2 = make_norm(6, norm_type)

        self.conv3 = nn.Conv2d(6, 12, kernel_size=3, stride=1)
        self.activation3 = nn.Softsign()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout2d(p=0.2)
        self.bn3 = make_norm(12, norm_type)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(588, num_classes)

    def forward(self, x):
        x = self.bn1(self.dropout1(self.pool1(self.activation1(self.conv1(x)))))
        x = self.bn2(self.dropout2(self.pool2(self.activation2(self.conv2(x)))))
        x = self.bn3(self.dropout3(self.pool3(self.activation3(self.conv3(x)))))
        return self.fc1(self.flatten(x))


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
