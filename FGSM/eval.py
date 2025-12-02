#!/usr/bin/env python3
# eval.py
from __future__ import annotations
import argparse, os
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
import matplotlib.pyplot as plt

from model import Net
from attacks import fgsm_linf, pgd_linf, pgd_l2
from utils import parse_float_or_frac

CLASSES = ["airplane","automobile","bird","cat","deer","dog","frog","horse","ship","truck"]

def cm_np(y_true: np.ndarray, y_pred: np.ndarray, n=10) -> np.ndarray:
    cm = np.zeros((n,n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm

def plot_cm(cm: np.ndarray, out_png: str, title: str):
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

@torch.no_grad()
def accuracy(model, loader, attack: str, eps_linf, eps_l2, steps, alpha_linf, alpha_l2):
    model.eval()
    ok, tot = 0, 0
    for x, y in loader:
        x, y = x.to(next(model.parameters()).device), y.to(next(model.parameters()).device)

        if attack == "none":
            x_in = x
        else:
            with torch.enable_grad():
                if attack == "fgsm":
                    x_in = fgsm_linf(model, x, y, eps=eps_linf, random_start=False)
                elif attack == "pgdlinf":
                    x_in = pgd_linf(model, x, y, eps=eps_linf, steps=steps, alpha=alpha_linf, random_start=True)
                elif attack == "pgdl2":
                    x_in = pgd_l2(model, x, y, eps=eps_l2, steps=steps, alpha=alpha_l2, random_start=True)
                else:
                    raise ValueError("attack must be none|fgsm|pgdlinf|pgdl2")

        pred = model(x_in).argmax(1)
        ok += (pred == y).sum().item()
        tot += y.size(0)
    return 100.0 * ok / max(tot, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="models/default_model.pth")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--valid-size", type=int, default=1024)

    ap.add_argument("--eps-linf", type=parse_float_or_frac, default=parse_float_or_frac("8/255"))
    ap.add_argument("--eps-l2", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=20)

    ap.add_argument("--cm", action="store_true")
    ap.add_argument("--cm-attack", type=str, default="none", choices=["none","fgsm","pgdlinf","pgdl2"])
    ap.add_argument("--out-dir", type=str, default="runs/eval")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    model = Net().to(device)
    model.load(args.model, map_location=device)
    model.eval()

    tfm = T.Compose([T.ToTensor()])
    ds = torchvision.datasets.CIFAR10("./data", train=True, download=True, transform=tfm)
    idx = list(range(len(ds)))[:args.valid_size]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=args.batch_size, shuffle=False)

    alpha_linf = args.eps_linf * 2.0 / max(args.steps, 1)
    alpha_l2   = args.eps_l2   * 2.0 / max(args.steps, 1)

    acc_nat = accuracy(model, loader, "none", args.eps_linf, args.eps_l2, args.steps, alpha_linf, alpha_l2)
    acc_fgsm = accuracy(model, loader, "fgsm", args.eps_linf, args.eps_l2, args.steps, alpha_linf, alpha_l2)
    acc_pgdlinf = accuracy(model, loader, "pgdlinf", args.eps_linf, args.eps_l2, args.steps, alpha_linf, alpha_l2)
    acc_pgdl2 = accuracy(model, loader, "pgdl2", args.eps_linf, args.eps_l2, args.steps, alpha_linf, alpha_l2)

    agg = acc_pgdlinf + acc_pgdl2
    print(f"acc_nat={acc_nat:.2f} | acc_fgsm={acc_fgsm:.2f} | acc_pgdlinf={acc_pgdlinf:.2f} | acc_pgdl2={acc_pgdl2:.2f} | agg={agg:.2f}")

    if args.cm:
        os.makedirs(args.out_dir, exist_ok=True)
        y_true, y_pred = [], []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if args.cm_attack == "none":
                x_in = x
            else:
                with torch.enable_grad():
                    if args.cm_attack == "fgsm":
                        x_in = fgsm_linf(model, x, y, eps=args.eps_linf, random_start=False)
                    elif args.cm_attack == "pgdlinf":
                        x_in = pgd_linf(model, x, y, eps=args.eps_linf, steps=args.steps, alpha=alpha_linf, random_start=True)
                    else:
                        x_in = pgd_l2(model, x, y, eps=args.eps_l2, steps=args.steps, alpha=alpha_l2, random_start=True)

            pred = model(x_in).argmax(1)
            y_true.append(y.detach().cpu().numpy())
            y_pred.append(pred.detach().cpu().numpy())

        y_true = np.concatenate(y_true)
        y_pred = np.concatenate(y_pred)
        cm = cm_np(y_true, y_pred)

        out_png = os.path.join(args.out_dir, f"confusion_{args.cm_attack}.png")
        plot_cm(cm, out_png, f"Confusion matrix ({args.cm_attack})")

if __name__ == "__main__":
    main()
