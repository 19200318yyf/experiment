"""FL-FD 用 CNN 模型与数据集。"""
import torch
from torch import nn
from torch.utils.data import Dataset


class MyDataset(Dataset):
    def __init__(self, inputs, labels):
        self.inputs = inputs
        self.labels = labels

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.labels[index]


def _make_norm(num_channels, norm_type="batchnorm"):
    if norm_type == "groupnorm":
        groups = 1 if num_channels < 6 else 3
        return nn.GroupNorm(groups, num_channels)
    return nn.BatchNorm2d(num_channels)


class MyModel(nn.Module):
    """论文 3 层 CNN（输入 3×70×70 → fc 588 → num_classes）。"""

    def __init__(self, num_classes=11, norm_type="batchnorm"):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, kernel_size=3, stride=1)
        self.activation1 = nn.Softsign()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout1 = nn.Dropout2d(p=0.2)
        self.bn1 = _make_norm(3, norm_type)

        self.conv2 = nn.Conv2d(3, 6, kernel_size=3, stride=1)
        self.activation2 = nn.Softsign()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout2 = nn.Dropout2d(p=0.2)
        self.bn2 = _make_norm(6, norm_type)

        self.conv3 = nn.Conv2d(6, 12, kernel_size=3, stride=1)
        self.activation3 = nn.Softsign()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.dropout3 = nn.Dropout2d(p=0.2)
        self.bn3 = _make_norm(12, norm_type)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(588, num_classes)

    def forward(self, x):
        x = self.bn1(self.dropout1(self.pool1(self.activation1(self.conv1(x)))))
        x = self.bn2(self.dropout2(self.pool2(self.activation2(self.conv2(x)))))
        x = self.bn3(self.dropout3(self.pool3(self.activation3(self.conv3(x)))))
        return self.fc1(self.flatten(x))


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
