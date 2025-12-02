#!/usr/bin/env python3
# plot.py
from __future__ import annotations
import argparse, os, csv
import numpy as np
import matplotlib.pyplot as plt

def to_float(x):
    if x is None:
        return None
    if x == "" or x == "None" or x == "nan":
        return None
    return float(x)

def load_csv(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True, help="run dir containing metrics.csv")
    args = ap.parse_args()

    csv_path = os.path.join(args.run, "metrics.csv")
    rows = load_csv(csv_path)

    epochs = [int(r["epoch"]) for r in rows]
    lr = [to_float(r["lr"]) for r in rows]
    train_loss = [to_float(r["train_loss"]) for r in rows]
    val_loss = [to_float(r["val_loss"]) for r in rows]
    acc_nat = [to_float(r["acc_nat"]) for r in rows]
    acc_linf = [to_float(r["acc_pgdlinf"]) for r in rows]
    acc_l2 = [to_float(r["acc_pgdl2"]) for r in rows]
    agg = [to_float(r["agg"]) for r in rows]
    mode = rows[0].get("mode", "run")

    # 1) Accuracy plot
    plt.figure(figsize=(10,6))
    plt.plot(epochs, acc_nat, label="acc_nat")
    plt.plot(epochs, acc_linf, label="acc_pgdlinf")
    plt.plot(epochs, acc_l2, label="acc_pgdl2")
    plt.plot(epochs, agg, label="agg (=linf+l2)")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy / agg")
    plt.title(f"Accuracies — {mode}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out1 = os.path.join(args.run, "curves_acc.png")
    plt.savefig(out1, dpi=160)
    print("Saved:", out1)

    # 2) Loss + LR plot
    plt.figure(figsize=(10,6))
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Loss — {mode}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out2 = os.path.join(args.run, "curves_loss.png")
    plt.savefig(out2, dpi=160)
    print("Saved:", out2)

    plt.figure(figsize=(10,4))
    plt.plot(epochs, lr)
    plt.xlabel("Epoch")
    plt.ylabel("LR")
    plt.title(f"Learning rate — {mode}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    out3 = os.path.join(args.run, "curves_lr.png")
    plt.savefig(out3, dpi=160)
    print("Saved:", out3)

if __name__ == "__main__":
    main()
