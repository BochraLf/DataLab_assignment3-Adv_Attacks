# data.py
from __future__ import annotations
import torch
import torchvision
import torchvision.transforms as T

def make_loaders(data_root="./data", valid_size=1024, batch_size=256, workers=4):
    # training augmentation
    train_tfm = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    eval_tfm = T.Compose([T.ToTensor()])

    ds_train = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_tfm)
    ds_eval  = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=eval_tfm)

    idx = list(range(len(ds_train)))
    train_idx = idx[valid_size:]
    val_idx = idx[:valid_size]

    train_loader = torch.utils.data.DataLoader(
        ds_train, batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(train_idx),
        num_workers=workers, pin_memory=True, persistent_workers=(workers > 0)
    )
    val_loader = torch.utils.data.DataLoader(
        ds_eval, batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(val_idx),
        num_workers=workers, pin_memory=True, persistent_workers=(workers > 0)
    )
    return train_loader, val_loader
