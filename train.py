#!/usr/bin/env python3
# train.py
from __future__ import annotations
import os, time, json, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as T
from tqdm import tqdm

from model import Net

def ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)

def save_state_dict_fp16(model: nn.Module, path: str) -> None:
    sd = model.state_dict()
    sd16 = {k: (v.half() if torch.is_floating_point(v) else v) for k, v in sd.items()}
    ensure_dir(os.path.dirname(path) or ".")
    torch.save(sd16, path)

def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    return (logits.argmax(1) == y).float().mean().item()

def l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.size(0), -1).norm(p=2, dim=1)

@torch.enable_grad()
def fgsm_linf_rs(model, x, y, eps: float, random_start: bool = True, amp: bool = False):
    # craft x_adv that maximizes CE, L∞ ball
    x0 = x.detach()
    x_adv = x0
    if random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = x_adv.clamp(0, 1)

    x_adv = x_adv.detach().requires_grad_(True)
    with torch.cuda.amp.autocast(enabled=amp):
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
    (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)
    x_adv = (x_adv.detach() + eps * g.sign()).clamp(0, 1)
    # project to eps-ball around x0
    delta = torch.clamp(x_adv - x0, -eps, eps)
    return (x0 + delta).clamp(0, 1).detach()

@torch.enable_grad()
def pgd_linf(model, x, y, eps: float, steps: int, alpha: float, amp: bool = False, random_start: bool = True):
    x0 = x.detach()
    x_adv = x0.clone()
    if random_start:
        x_adv = (x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)).clamp(0, 1)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.cuda.amp.autocast(enabled=amp):
            loss = F.cross_entropy(model(x_adv), y)
        (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)
        x_adv = x_adv.detach() + alpha * g.sign()
        delta = torch.clamp(x_adv - x0, -eps, eps)
        x_adv = (x0 + delta).clamp(0, 1)
    return x_adv.detach()

@torch.enable_grad()
def pgd_l2(model, x, y, eps: float, steps: int, alpha: float, amp: bool = False, random_start: bool = True):
    x0 = x.detach()
    x_adv = x0.clone()

    if random_start:
        r = torch.randn_like(x_adv)
        r = r / (l2_norm(r).view(-1,1,1,1) + 1e-12)
        # rayon aléatoire dans la boule L2
        rad = torch.rand(x_adv.size(0), device=x_adv.device).view(-1,1,1,1)
        x_adv = (x_adv + eps * rad * r).clamp(0, 1)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.cuda.amp.autocast(enabled=amp):
            loss = F.cross_entropy(model(x_adv), y)
        (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

        # step L2
        g_norm = l2_norm(g).view(-1,1,1,1) + 1e-12
        x_adv = x_adv.detach() + alpha * (g / g_norm)

        # projection sur boule L2
        d = x_adv - x0
        d_norm = l2_norm(d).view(-1,1,1,1) + 1e-12
        factor = torch.minimum(torch.ones_like(d_norm), eps / d_norm)
        x_adv = (x0 + d * factor).clamp(0, 1)

    return x_adv.detach()

@torch.no_grad()
def eval_nat(model, loader, device, max_batches=None, amp=False):
    model.eval()
    tot = 0; ok = 0; loss_sum = 0.0
    for b, (x,y) in enumerate(loader):
        if max_batches is not None and b >= max_batches: break
        x,y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
        loss_sum += loss.item()
        ok += (logits.argmax(1) == y).sum().item()
        tot += x.size(0)
    return (loss_sum/max(tot,1), 100.0*ok/max(tot,1))

@torch.no_grad()
def eval_robust_quick(model, loader, device, linf_eps, l2_eps, steps_linf, steps_l2, max_batches=None, amp=False):
    model.eval()
    tot=0; ok_linf=0; ok_l2=0
    alpha_linf = linf_eps / max(steps_linf,1) * 2.0
    alpha_l2   = l2_eps / max(steps_l2,1) * 2.0
    for b,(x,y) in enumerate(loader):
        if max_batches is not None and b>=max_batches: break
        x,y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # IMPORTANT: craft adv needs grad, so temporarily enable it
        with torch.enable_grad():
            x_linf = pgd_linf(model, x, y, eps=linf_eps, steps=steps_linf, alpha=alpha_linf, amp=amp)
            x_l2   = pgd_l2(model, x, y, eps=l2_eps,   steps=steps_l2,   alpha=alpha_l2,   amp=amp)

        with torch.cuda.amp.autocast(enabled=amp):
            pred_linf = model(x_linf).argmax(1)
            pred_l2   = model(x_l2).argmax(1)

        ok_linf += (pred_linf == y).sum().item()
        ok_l2   += (pred_l2   == y).sum().item()
        tot += x.size(0)

    acc_linf = 100.0*ok_linf/max(tot,1)
    acc_l2   = 100.0*ok_l2/max(tot,1)
    return acc_linf, acc_l2

def make_loaders(data_root="./data", valid_size=1024, batch_size=256, workers=4):
    # ATTENTION: pour coller à test_project.py du prof -> CIFAR10(train=True) + split premiers 1024
    train_tfm = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    test_tfm = T.Compose([T.ToTensor()])

    ds_full = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=train_tfm)
    ds_val  = torchvision.datasets.CIFAR10(root=data_root, train=True, download=True, transform=test_tfm)

    idx = list(range(len(ds_full)))
    train_idx = idx[valid_size:]
    val_idx   = idx[:valid_size]

    train_loader = torch.utils.data.DataLoader(
        ds_full, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(train_idx),
        num_workers=workers, pin_memory=True, persistent_workers=(workers>0)
    )
    val_loader = torch.utils.data.DataLoader(
        ds_val, batch_size=batch_size, sampler=torch.utils.data.SubsetRandomSampler(val_idx),
        num_workers=workers, pin_memory=True, persistent_workers=(workers>0)
    )
    return train_loader, val_loader

def train_one_epoch(model, loader, device, opt, amp: bool, adv_train: str,
                    attack_every: int, linf_eps: float, pgd_steps: int):
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    loss_meter = 0.0
    n = 0
    for it, (x,y) in enumerate(tqdm(loader, desc="train", leave=False)):
        x,y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        # fast adversarial training (FGSM-RS) souvent, PGD parfois
        if adv_train != "none":
            if adv_train == "fast":
                do_attack = (attack_every > 0 and (it % attack_every == 0))
                if do_attack:
                    x_in = fgsm_linf_rs(model, x, y, eps=linf_eps, random_start=True, amp=amp)
                else:
                    x_in = x
            elif adv_train == "pgd":
                alpha = linf_eps / max(pgd_steps,1) * 2.0
                x_in = pgd_linf(model, x, y, eps=linf_eps, steps=pgd_steps, alpha=alpha, amp=amp, random_start=True)
            else:
                x_in = x
        else:
            x_in = x

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(x_in)
            loss = F.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

        loss_meter += loss.item() * x.size(0)
        n += x.size(0)

    return loss_meter / max(n,1)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--data_root", type=str, default="./data")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.2)
    p.add_argument("--wd", type=float, default=5e-4)

    p.add_argument("--adv_train", type=str, default="fast", choices=["none","fast","pgd"])
    p.add_argument("--attack_every", type=int, default=2)   # fast: attaque 1 batch sur N
    p.add_argument("--linf_eps", type=float, default=8/255)
    p.add_argument("--pgd_steps_train", type=int, default=5)

    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--eval_batches", type=int, default=None)
    p.add_argument("--eval_steps_linf", type=int, default=3)
    p.add_argument("--eval_steps_l2", type=int, default=3)
    p.add_argument("--l2_eps", type=float, default=0.5)

    p.add_argument("--amp", action="store_true")
    p.add_argument("--channels_last", action="store_true")
    p.add_argument("--export_default", action="store_true")

    args = p.parse_args()

    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    ensure_dir(args.out)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    train_loader, val_loader = make_loaders(
        data_root=args.data_root, valid_size=1024,
        batch_size=args.batch_size, workers=args.workers
    )

    model = Net().to(device)
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last)

    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_agg = -1.0
    metrics_path = os.path.join(args.out, "metrics.csv")
    with open(metrics_path, "w") as f:
        f.write("epoch,train_loss,val_loss,acc_nat,acc_pgdlinf,acc_pgdl2,agg,time_sec\n")

    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        tr_loss = train_one_epoch(
            model, train_loader, device, opt,
            amp=args.amp,
            adv_train=args.adv_train,
            attack_every=args.attack_every,
            linf_eps=args.linf_eps,
            pgd_steps=args.pgd_steps_train,
        )
        sched.step()

        val_loss, acc_nat = eval_nat(model, val_loader, device, max_batches=args.eval_batches, amp=args.amp)

        acc_linf = float("nan")
        acc_l2   = float("nan")
        agg      = float("nan")

        if args.eval_every > 0 and (epoch % args.eval_every == 0):
            acc_linf, acc_l2 = eval_robust_quick(
                model, val_loader, device,
                linf_eps=args.linf_eps, l2_eps=args.l2_eps,
                steps_linf=args.eval_steps_linf, steps_l2=args.eval_steps_l2,
                max_batches=args.eval_batches,
                amp=args.amp
            )
            agg = acc_linf + acc_l2  

            # sauvegarde meilleur sur agg
            if agg > best_agg:
                best_agg = agg
                save_state_dict_fp16(model, os.path.join("models", "default_model.pth"))
                print("Updated models/default_model.pth | best_agg =", best_agg)

        dt = time.time() - t0

        print(f"Epoch {epoch:03d} | train_loss {tr_loss:.4f} | val_loss {val_loss:.4f} | "
              f"acc_nat {acc_nat:.2f}% | acc_pgdlinf {acc_linf}% | acc_pgdl2 {acc_l2}% | agg {agg} | time {dt:.1f}s")

        with open(metrics_path, "a") as f:
            f.write(f"{epoch},{tr_loss:.6f},{val_loss:.6f},{acc_nat:.4f},{acc_linf},{acc_l2},{agg},{dt:.3f}\n")

    # export_default: copie dans runs aussi
    if args.export_default:
        out_path = os.path.join(args.out, "default_model.pth")
        if os.path.exists(os.path.join("models","default_model.pth")):
            import shutil
            shutil.copy2(os.path.join("models","default_model.pth"), out_path)
            print("Exported:", out_path)

if __name__ == "__main__":
    main()
