#!/usr/bin/env python3
# model.py
from __future__ import annotations

import os
import torch
import torch.nn as nn
import torch.nn.functional as F

_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD  = (0.2470, 0.2435, 0.2616)

class _Normalize(nn.Module):
    def __init__(self, mean=_CIFAR10_MEAN, std=_CIFAR10_STD):
        super().__init__()
        m = torch.tensor(mean).view(1, 3, 1, 1)
        s = torch.tensor(std).view(1, 3, 1, 1)
        self.register_buffer("mean", m)
        self.register_buffer("std", s)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

class _BasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, drop_rate: float):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)

        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, 3, stride=1, padding=1, bias=False)

        self.drop_rate = float(drop_rate)
        self.equal_in_out = (in_planes == out_planes)
        self.shortcut = None
        if not self.equal_in_out:
            self.shortcut = nn.Conv2d(in_planes, out_planes, 1, stride=stride, padding=0, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu1(self.bn1(x))
        shortcut = x if self.equal_in_out else self.shortcut(out)  # pre-activation skip
        out = self.conv1(out)
        out = self.relu2(self.bn2(out))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        out = self.conv2(out)
        return out + shortcut

class _NetworkBlock(nn.Module):
    def __init__(self, nb_layers: int, in_planes: int, out_planes: int, stride: int, drop_rate: float):
        super().__init__()
        layers = []
        for i in range(nb_layers):
            layers.append(
                _BasicBlock(
                    in_planes=in_planes if i == 0 else out_planes,
                    out_planes=out_planes,
                    stride=stride if i == 0 else 1,
                    drop_rate=drop_rate,
                )
            )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class _WideResNet(nn.Module):
    def __init__(self, depth: int = 28, widen_factor: int = 10, drop_rate: float = 0.0, num_classes: int = 10):
        super().__init__()
        assert (depth - 4) % 6 == 0, "WRN depth must be 6n+4"
        n = (depth - 4) // 6
        k = int(widen_factor)

        n_channels = [16, 16 * k, 32 * k, 64 * k]

        self.conv1 = nn.Conv2d(3, n_channels[0], 3, stride=1, padding=1, bias=False)
        self.block1 = _NetworkBlock(n, n_channels[0], n_channels[1], stride=1, drop_rate=drop_rate)
        self.block2 = _NetworkBlock(n, n_channels[1], n_channels[2], stride=2, drop_rate=drop_rate)
        self.block3 = _NetworkBlock(n, n_channels[2], n_channels[3], stride=2, drop_rate=drop_rate)
        self.bn = nn.BatchNorm2d(n_channels[3])
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(n_channels[3], num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn(out))
        out = F.adaptive_avg_pool2d(out, 1).view(out.size(0), -1)
        return self.fc(out)  # logits

class Net(nn.Module):
    model_file = "models/default_model.pth"

    def __init__(self):
        super().__init__()
        self.norm = _Normalize()
        self.backbone = _WideResNet(depth=28, widen_factor=10, drop_rate=0.0, num_classes=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # input: ToTensor() -> [0,1]
        x = self.norm(x)
        logits = self.backbone(x)
        # output log-prob like baseline repo (robust to whichever loss the tester uses)
        return F.log_softmax(logits, dim=1)

    def save(self, model_file: str) -> None:
        os.makedirs(os.path.dirname(model_file) or ".", exist_ok=True)
        torch.save(self.state_dict(), model_file)

    def load(self, model_file: str, map_location=None) -> None:
        sd = torch.load(model_file, map_location=map_location)
        self.load_state_dict(sd)

    def load_for_testing(self, project_dir: str = "./") -> None:
        path = os.path.join(project_dir, Net.model_file)
        self.load(path, map_location="cpu")
