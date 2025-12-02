#!/usr/bin/env python3
# train.py
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from tqdm import tqdm

from model import Net  # doit exister (plateforme prof)


# -------------------------
# Speed / GPU helpers
# -------------------------
def setup_torch_speed() -> None:
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(obj, path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def append_csv_row(path: str, fieldnames, row: Dict) -> None:
    new_file = not os.path.exists(path)
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            w.writeheader()
        w.writerow(row)


# -------------------------
# CIFAR10 loaders
# -------------------------
def get_loaders(
    data_root: str,
    batch_size: int,
    workers: int,
    valid_size: int = 1024,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    tf_train = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    tf_valid = T.Compose([T.ToTensor()])  # ne pas changer: cohérent plateforme

    train_ds = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=tf_train)
    valid_ds = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=tf_valid)

    indices = list(range(len(train_ds)))
    valid_idx = indices[:valid_size]
    train_idx = indices[valid_size:]

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(train_idx),
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
        prefetch_factor=2 if workers > 0 else None,
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_ds,
        batch_size=min(512, batch_size),
        sampler=torch.utils.data.SubsetRandomSampler(valid_idx),
        num_workers=workers,
        pin_memory=True,
        persistent_workers=(workers > 0),
        prefetch_factor=2 if workers > 0 else None,
    )
    return train_loader, valid_loader


# -------------------------
# Attacks (FIXED: NO @torch.no_grad on these)
# + works under channels_last (reshape not view)
# -------------------------
def clamp01(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0.0, 1.0)


def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.size(0), -1).norm(p=2, dim=1)


def fgsm_linf_rs(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    random_start: bool = True,
    amp: bool = False,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    eps = float(eps)
    x0 = x.detach()
    x_adv = x0.clone()

    if random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = clamp01(x_adv)

    x_adv = x_adv.detach().requires_grad_(True)

    with torch.enable_grad():
        with torch.cuda.amp.autocast(enabled=(amp and x_adv.is_cuda)):
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y)
        (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

    x_adv = x_adv.detach() + eps * g.sign()
    x_adv = clamp01(x_adv)

    model.train(was_training)
    return x_adv.detach()


def pgd_linf(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    steps: int,
    alpha: Optional[float] = None,
    random_start: bool = True,
    amp: bool = False,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    eps = float(eps)
    steps = int(steps)
    if alpha is None:
        alpha = max(eps / max(steps, 1), eps / 4.0)

    x0 = x.detach()
    x_adv = x0.clone()

    if random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = clamp01(x_adv)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.enable_grad():
            with torch.cuda.amp.autocast(enabled=(amp and x_adv.is_cuda)):
                logits = model(x_adv)
                loss = F.cross_entropy(logits, y)
            (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

        x_adv = x_adv.detach() + alpha * g.sign()
        delta = (x_adv - x0).clamp(-eps, eps)
        x_adv = clamp01(x0 + delta)

    model.train(was_training)
    return x_adv.detach()


def pgd_l2(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    steps: int,
    alpha: Optional[float] = None,
    random_start: bool = True,
    amp: bool = False,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    eps = float(eps)
    steps = int(steps)
    if alpha is None:
        alpha = eps / max(steps, 1)

    x0 = x.detach()

    if random_start:
        delta = torch.randn_like(x0)
        delta = delta / (l2_norm(delta).reshape(-1, 1, 1, 1) + 1e-12)
        rad = torch.rand((x0.size(0), 1, 1, 1), device=x0.device) * eps
        delta = delta * rad
    else:
        delta = torch.zeros_like(x0)

    x_adv = clamp01(x0 + delta)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.enable_grad():
            with torch.cuda.amp.autocast(enabled=(amp and x_adv.is_cuda)):
                logits = model(x_adv)
                loss = F.cross_entropy(logits, y)
            (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

        g = g.detach()
        g_norm = l2_norm(g).reshape(-1, 1, 1, 1) + 1e-12
        x_adv = x_adv.detach() + alpha * (g / g_norm)

        delta = x_adv - x0
        d_norm = l2_norm(delta).reshape(-1, 1, 1, 1) + 1e-12
        factor = torch.minimum(torch.ones_like(d_norm), torch.tensor(eps, device=d_norm.device) / d_norm)
        delta = delta * factor
        x_adv = clamp01(x0 + delta)

    model.train(was_training)
    return x_adv.detach()


# -------------------------
# EMA (fix: ignore non-float tensors)
# -------------------------
class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k] = v.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        sd = model.state_dict()
        for k, v in sd.items():
            if not v.is_floating_point():
                continue
            if k not in self.shadow:
                self.shadow[k] = v.detach().clone()
            else:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=(1.0 - self.decay))

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        backup = {}
        sd = model.state_dict()
        for k, v in sd.items():
            if v.is_floating_point() and k in self.shadow:
                backup[k] = v.detach().clone()
                v.copy_(self.shadow[k])
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        sd = model.state_dict()
        for k, v in backup.items():
            sd[k].copy_(v)


# -------------------------
# Eval
# -------------------------
@torch.no_grad()
def eval_clean(model: nn.Module, loader, device, amp: bool, channels_last: bool) -> Tuple[float, float]:
    model.eval()
    total, correct = 0, 0
    loss_sum = 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if channels_last and x.is_cuda:
            x = x.to(memory_format=torch.channels_last)

        with torch.cuda.amp.autocast(enabled=(amp and x.is_cuda)):
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")

        loss_sum += loss.item()
        correct += (logits.argmax(1) == y).sum().item()
        total += x.size(0)

    return (loss_sum / max(total, 1)), (100.0 * correct / max(total, 1))


@torch.no_grad()
def eval_robust_quick(
    model: nn.Module,
    loader,
    device,
    linf_eps: float,
    l2_eps: float,
    linf_steps: int,
    l2_steps: int,
    amp: bool,
    channels_last: bool,
    max_batches: int,
) -> Tuple[float, float]:
    model.eval()
    total = 0
    ok_linf = 0
    ok_l2 = 0

    for b, (x, y) in enumerate(loader):
        if b >= max_batches:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if channels_last and x.is_cuda:
            x = x.to(memory_format=torch.channels_last)

        # attaques (internes: enable_grad, donc OK malgré @torch.no_grad ici)
        x_linf = pgd_linf(model, x, y, eps=linf_eps, steps=linf_steps, amp=amp)
        x_l2 = pgd_l2(model, x, y, eps=l2_eps, steps=l2_steps, amp=amp)

        with torch.cuda.amp.autocast(enabled=(amp and x.is_cuda)):
            pred_linf = model(x_linf).argmax(1)
            pred_l2 = model(x_l2).argmax(1)

        ok_linf += (pred_linf == y).sum().item()
        ok_l2 += (pred_l2 == y).sum().item()
        total += x.size(0)

    return (100.0 * ok_linf / max(total, 1)), (100.0 * ok_l2 / max(total, 1))


# -------------------------
# Train loop
# -------------------------
def train_one_epoch(
    model: nn.Module,
    loader,
    device,
    opt: torch.optim.Optimizer,
    scaler: Optional[torch.cuda.amp.GradScaler],
    adv_train: str,
    attack_every: int,
    linf_eps: float,
    linf_steps: int,
    l2_eps: float,
    l2_steps: int,
    amp: bool,
    channels_last: bool,
    ema: Optional[EMA],
) -> float:
    model.train()
    loss_sum = 0.0
    n = 0

    pbar = tqdm(loader, desc="train", leave=False)
    for it, (x, y) in enumerate(pbar):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if channels_last and x.is_cuda:
            x = x.to(memory_format=torch.channels_last)

        do_attack = (attack_every <= 1) or (it % attack_every == 0)

        if adv_train == "none" or not do_attack:
            x_in = x
        elif adv_train == "fast":
            x_in = fgsm_linf_rs(model, x, y, eps=linf_eps, random_start=True, amp=amp)
        elif adv_train == "linf":
            x_in = pgd_linf(model, x, y, eps=linf_eps, steps=linf_steps, amp=amp)
        elif adv_train == "l2":
            x_in = pgd_l2(model, x, y, eps=l2_eps, steps=l2_steps, amp=amp)
        elif adv_train == "both":
            if (it % 2) == 0:
                x_in = pgd_linf(model, x, y, eps=linf_eps, steps=linf_steps, amp=amp)
            else:
                x_in = pgd_l2(model, x, y, eps=l2_eps, steps=l2_steps, amp=amp)
        else:
            raise ValueError(f"Unknown adv_train={adv_train}")

        opt.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=(amp and x.is_cuda)):
            logits = model(x_in)
            loss = F.cross_entropy(logits, y)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            opt.step()

        if ema is not None:
            ema.update(model)

        bs = x.size(0)
        loss_sum += loss.item() * bs
        n += bs
        pbar.set_postfix(loss=(loss_sum / max(n, 1)))

    return loss_sum / max(n, 1)


# -------------------------
# Main
# -------------------------
def main() -> None:
    setup_torch_speed()

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--data_root", type=str, default="./data")

    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--valid_size", type=int, default=1024)

    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--weight_decay", type=float, default=5e-4)
    p.add_argument("--momentum", type=float, default=0.9)

    p.add_argument("--adv_train", type=str, default="fast", choices=["none", "fast", "linf", "l2", "both"])
    p.add_argument("--attack_every", type=int, default=2)

    p.add_argument("--linf_eps", type=float, default=8 / 255)
    p.add_argument("--linf_steps", type=int, default=10)
    p.add_argument("--l2_eps", type=float, default=0.5)
    p.add_argument("--l2_steps", type=int, default=10)

    p.add_argument("--amp", action="store_true")
    p.add_argument("--channels_last", action="store_true")

    p.add_argument("--ema", action="store_true")
    p.add_argument("--ema_decay", type=float, default=0.999)

    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--eval_batches", type=int, default=4)
    p.add_argument("--eval_steps_linf", type=int, default=3)
    p.add_argument("--eval_steps_l2", type=int, default=3)

    p.add_argument("--cpu", action="store_true")
    p.add_argument("--export_default", action="store_true")
    args = p.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    ensure_dir(args.out)
    ensure_dir("models")
    save_json(vars(args), os.path.join(args.out, "args.json"))

    train_loader, valid_loader = get_loaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        workers=args.workers,
        valid_size=args.valid_size,
    )

    model = Net().to(device)
    if args.channels_last and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    opt = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and device.type == "cuda"))

    ema = EMA(model, decay=args.ema_decay) if args.ema else None

    best_agg = -1.0
    best_path = os.path.join(args.out, "best.pth")
    last_path = os.path.join(args.out, "last.pth")
    history_json_path = os.path.join(args.out, "history.json")
    history_csv_path = os.path.join(args.out, "history.csv")
    history = []

    csv_fields = [
        "epoch", "lr", "train_loss", "val_loss",
        "acc_nat", "acc_pgdlinf", "acc_pgdl2", "agg", "time_sec"
    ]

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        tr_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            device=device,
            opt=opt,
            scaler=scaler if (args.amp and device.type == "cuda") else None,
            adv_train=args.adv_train,
            attack_every=max(1, args.attack_every),
            linf_eps=args.linf_eps,
            linf_steps=args.linf_steps,
            l2_eps=args.l2_eps,
            l2_steps=args.l2_steps,
            amp=(args.amp and device.type == "cuda"),
            channels_last=(args.channels_last and device.type == "cuda"),
            ema=ema,
        )
        scheduler.step()

        # eval with EMA weights if enabled
        backup = ema.copy_to(model) if ema is not None else None
        val_loss, acc_nat = eval_clean(
            model, valid_loader, device,
            amp=(args.amp and device.type == "cuda"),
            channels_last=(args.channels_last and device.type == "cuda"),
        )

        if (epoch % args.eval_every) == 0:
            acc_linf, acc_l2 = eval_robust_quick(
                model, valid_loader, device,
                linf_eps=args.linf_eps, l2_eps=args.l2_eps,
                linf_steps=args.eval_steps_linf, l2_steps=args.eval_steps_l2,
                amp=(args.amp and device.type == "cuda"),
                channels_last=(args.channels_last and device.type == "cuda"),
                max_batches=args.eval_batches,
            )
        else:
            acc_linf, acc_l2 = float("nan"), float("nan")

        if backup is not None:
            ema.restore(model, backup)

        agg = (acc_linf + acc_l2) if (acc_linf == acc_linf and acc_l2 == acc_l2) else float("nan")
        dt = time.time() - t0
        lr = opt.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d} | train_loss {tr_loss:.4f} | val_loss {val_loss:.4f} | "
            f"acc_nat {acc_nat:.2f}% | acc_pgdlinf {acc_linf:.2f}% | acc_pgdl2 {acc_l2:.2f}% | "
            f"agg {agg:.2f} | time {dt:.1f}s"
        )

        row = dict(
            epoch=epoch, lr=lr, train_loss=tr_loss, val_loss=val_loss,
            acc_nat=acc_nat, acc_pgdlinf=acc_linf, acc_pgdl2=acc_l2,
            agg=agg, time_sec=dt
        )
        history.append(row)
        save_json(history, history_json_path)
        append_csv_row(history_csv_path, csv_fields, row)

        torch.save(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "args": vars(args),
                "best_agg": best_agg,
                "ema": (ema.shadow if ema is not None else None),
            },
            last_path,
        )

        # update best only when robust evaluated
        if agg == agg and agg > best_agg:
            best_agg = agg
            torch.save(
                {
                    "epoch": epoch,
                    "state_dict": model.state_dict(),
                    "args": vars(args),
                    "best_agg": best_agg,
                    "ema": (ema.shadow if ema is not None else None),
                },
                best_path,
            )

            if args.export_default:
                # export EMA weights if enabled for best robustness
                if ema is not None:
                    backup2 = ema.copy_to(model)
                    torch.save(model.state_dict(), Net.model_file)
                    ema.restore(model, backup2)
                else:
                    torch.save(model.state_dict(), Net.model_file)
                print(f"Updated {Net.model_file} (best agg={best_agg:.2f})")

    print("Training done.")
    print("Last:", last_path)
    print("Best:", best_path)
    if args.export_default:
        print("Default model for platform:", Net.model_file)


if __name__ == "__main__":
    main()
