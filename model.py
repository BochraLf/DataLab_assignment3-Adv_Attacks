# models.py
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicCNN(nn.Module):
    """Conv+Pool + Conv+Pool + FC + FC + FC (comme ton notebook)."""
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # logits


class LeNet5(nn.Module):
    """
    LeNet5 "CIFAR compatible" (correspond typiquement aux shapes:
    conv1: [6,3,5,5], conv2: [16,6,5,5], fc1: [120,400], fc2: [84,120], fc3: [10,84].
    (C'est exactement ce que tu as utilisé pour charger default_model.pth.)
    """
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))  # 32->28->14
        x = self.pool(F.relu(self.conv2(x)))  # 14->10->5
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)  # logits


def build_model(name: str) -> nn.Module:
    name = name.lower()
    if name == "basiccnn":
        return BasicCNN()
    if name in ("lenet", "lenet5"):
        return LeNet5()
    raise ValueError(f"Unknown model '{name}'. Choose among: basiccnn, lenet5")
