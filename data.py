# data.py
from __future__ import annotations

from typing import Tuple, List

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms


CIFAR10_CLASSES: List[str] = [
    "airplane","automobile","bird","cat","deer",
    "dog","frog","horse","ship","truck"
]


def make_loaders(
    batch_size: int = 128,
    num_workers: int = 2,
    root: str = "./data",
) -> Tuple[DataLoader, DataLoader]:
    tfm = transforms.Compose([transforms.ToTensor()])
    train_ds = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tfm)
    test_ds = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=tfm)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    return train_loader, test_loader
