#!/usr/bin/env python3
# plot.py
from __future__ import annotations

import argparse
import os
import csv
from typing import List, Dict, Tuple

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np

from model import Net

CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def load_history_csv(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows

def to_float(x):
    if x is None:
        return None
    if x == "" or x == "None":
        return None
    return float(x)

def plot_curves(history_csv: str, out_png: str) -> None:
    rows = load_history_csv(history_csv)
    epochs = [int(r["epoch"]) for r in rows]
    acc_nat = [to_float(r["acc_nat"]) for r in rows]
    acc_linf = [to_float(r["acc_pgdlinf"]) for r in rows]
    acc_l2 = [to_float(r["acc_pgdl2"]) for r in rows]
    agg = [to_float(r["agg"]) for r in rows]

    plt.figure(figsize=(10,6))
    if any(v is not None for v in acc_nat):
        plt.plot(epochs, [v if v is not None else np.nan for v in acc_nat], label="acc_nat (%)")
    if any(v is not None for v in acc_linf):
        plt.plot(epochs, [v if v is not None else np.nan for v in acc_linf], label="acc_pgdlinf (%)")
    if any(v is not None for v in acc_l2):
        plt.plot(epochs, [v if v is not None else np.nan for v in acc_l2], label="acc_pgdl2 (%)")
    if any(v is not None for v in agg):
        plt.plot(epochs, [v if v is not None else np.nan for v in agg], label="agg")

    plt.xlabel("Epoch")
    plt.ylabel("Metric value")
    plt.title("Training curves")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    print("Saved:", out_png)

def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm

def plot_cm(cm: np.ndarray, out_png: str, title: str) -> None:
    plt.figure(figsize=(8,7))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick = np.arange(len(CLASSES))
    plt.xticks(tick, CLASSES, rotation=45, ha="right")
    plt.yticks(tick, CLASSES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    print("Saved:", out_png)

@torch.enable_grad()
def pgd_linf(model: Net, x: torch.Tensor, y: torch.Tensor, eps: float, steps: int, alpha: float) -> torch.Tensor:
    model.eval()
    x0 = x.detach()
    x_adv = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0,1)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        logp = model(x_adv)
        loss = F.nll_loss(logp, y)
        (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)
        x_adv = x_adv.detach() + alpha * g.sign()
        delta = torch.clamp(x_adv - x0, -eps, eps)
        x_adv = (x0 + delta).clamp(0,1)

    return x_adv.detach()

@torch.no_grad()
def run_confusion(model_path: str, out_dir: str, batch_size: int, adv: str, eps: float, steps: int) -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = Net().to(device)
    model.load(model_path, map_location=device)
    model.eval()

    tfm = transforms.Compose([transforms.ToTensor()])
    ds = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=tfm)

    # same split style as repo: first 1024 are validation
    idx = list(range(len(ds)))[:1024]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=batch_size, shuffle=False)

    y_true = []
    y_pred = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        if adv == "none":
            x_in = x
        elif adv == "linf":
            alpha = eps / max(steps, 1)
            with torch.enable_grad():
                x_in = pgd_linf(model, x, y, eps=eps, steps=steps, alpha=alpha)
        else:
            raise ValueError("adv must be none|linf")

        with torch.no_grad():
            logp = model(x_in)
            pred = logp.argmax(1)

        y_true.append(y.cpu().numpy())
        y_pred.append(pred.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    cm = confusion_matrix(y_true, y_pred, n_classes=10)
    if adv == "none":
        plot_cm(cm, os.path.join(out_dir, "confusion_clean.png"), "Confusion matrix (clean)")
    else:
        plot_cm(cm, os.path.join(out_dir, "confusion_adv_linf.png"), f"Confusion matrix (PGD-Linf eps={eps}, steps={steps})")

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True, help="run directory, e.g. runs/fast_wrn")
    ap.add_argument("--model", type=str, default="models/default_model.pth")
    ap.add_argument("--cm", action="store_true", help="also compute confusion matrices")
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--adv", type=str, default="none", choices=["none","linf"])
    ap.add_argument("--eps", type=float, default=8/255)
    ap.add_argument("--steps", type=int, default=10)
    args = ap.parse_args()

    hist = os.path.join(args.run, "history.csv")
    out_png = os.path.join(args.run, "curves.png")
    plot_curves(hist, out_png)

    if args.cm:
        run_confusion(args.model, args.run, args.batch_size, adv="none", eps=args.eps, steps=args.steps)
        if args.adv == "linf":
            run_confusion(args.model, args.run, args.batch_size, adv="linf", eps=args.eps, steps=args.steps)

if __name__ == "__main__":
    main()
