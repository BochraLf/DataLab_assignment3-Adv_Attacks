#!/usr/bin/env python3
# train_pgd.py
from __future__ import annotations
import argparse, os, time
import torch
import torch.nn.functional as F
import torch.optim as optim

from model import Net
from data import make_loaders
from attacks import pgd_linf, pgd_l2
from utils import parse_float_or_frac, set_seed, ensure_dir, CSVLogger

@torch.no_grad()
def eval_clean(model, loader):
    model.eval()
    ok, tot, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(next(model.parameters()).device), y.to(next(model.parameters()).device)
        logits = model(x)
        loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
        ok += (logits.argmax(1) == y).sum().item()
        tot += y.size(0)
    return loss_sum / max(tot, 1), 100.0 * ok / max(tot, 1)

@torch.no_grad()
def eval_robust(model, loader, eps_linf, eps_l2, steps_linf, steps_l2):
    model.eval()
    ok_linf, ok_l2, tot = 0, 0, 0
    alpha_linf = eps_linf * 2.0 / max(steps_linf, 1)
    alpha_l2   = eps_l2   * 2.0 / max(steps_l2, 1)

    for x, y in loader:
        x, y = x.to(next(model.parameters()).device), y.to(next(model.parameters()).device)

        with torch.enable_grad():
            x_linf = pgd_linf(model, x, y, eps=eps_linf, steps=steps_linf, alpha=alpha_linf, random_start=True)
            x_l2   = pgd_l2(model, x, y, eps=eps_l2, steps=steps_l2, alpha=alpha_l2, random_start=True)

        with torch.no_grad():
            ok_linf += (model(x_linf).argmax(1) == y).sum().item()
            ok_l2   += (model(x_l2).argmax(1) == y).sum().item()
            tot += y.size(0)

    acc_linf = 100.0 * ok_linf / max(tot, 1)
    acc_l2   = 100.0 * ok_l2   / max(tot, 1)
    return acc_linf, acc_l2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=5e-4)
    ap.add_argument("--momentum", type=float, default=0.9)

    # PGD training params
    ap.add_argument("--norm", type=str, default="linf", choices=["linf","l2"])
    ap.add_argument("--eps-train-linf", type=parse_float_or_frac, default=parse_float_or_frac("8/255"))
    ap.add_argument("--eps-train-l2", type=float, default=0.5)
    ap.add_argument("--steps-train", type=int, default=10)
    ap.add_argument("--alpha-train", type=float, default=None, help="if None: 2*eps/steps")
    ap.add_argument("--random-start", action="store_true", default=True)

    ap.add_argument("--clean-weight", type=float, default=0.0)
    ap.add_argument("--adv-weight", type=float, default=1.0)

    # Eval params
    ap.add_argument("--eps-linf", type=parse_float_or_frac, default=parse_float_or_frac("8/255"))
    ap.add_argument("--eps-l2", type=float, default=0.5)
    ap.add_argument("--eval-steps-linf", type=int, default=20)
    ap.add_argument("--eval-steps-l2", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=1)

    ap.add_argument("--save-best", action="store_true", default=True)
    ap.add_argument("--model-out", type=str, default="models/default_model.pth")
    args = ap.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    ensure_dir(args.out)
    ensure_dir(os.path.dirname(args.model_out) or ".")

    train_loader, val_loader = make_loaders(
        data_root="./data", valid_size=1024,
        batch_size=args.batch_size, workers=args.workers
    )

    model = Net().to(device)
    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    logger = CSVLogger(
        os.path.join(args.out, "metrics.csv"),
        fieldnames=["epoch","lr","train_loss","val_loss","acc_nat","acc_pgdlinf","acc_pgdl2","agg","mode"]
    )

    best_agg = -1e9

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()

        loss_sum, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.enable_grad():
                if args.norm == "linf":
                    eps = args.eps_train_linf
                    alpha = args.alpha_train if args.alpha_train is not None else (2.0 * eps / max(args.steps_train, 1))
                    x_adv = pgd_linf(model, x, y, eps=eps, steps=args.steps_train, alpha=alpha, random_start=args.random_start)
                else:
                    eps = args.eps_train_l2
                    alpha = args.alpha_train if args.alpha_train is not None else (2.0 * eps / max(args.steps_train, 1))
                    x_adv = pgd_l2(model, x, y, eps=eps, steps=args.steps_train, alpha=alpha, random_start=args.random_start)

            opt.zero_grad(set_to_none=True)

            logits_adv = model(x_adv)
            loss_adv = F.cross_entropy(logits_adv, y)

            if args.clean_weight > 0.0:
                logits_clean = model(x)
                loss_clean = F.cross_entropy(logits_clean, y)
                loss = args.adv_weight * loss_adv + args.clean_weight * loss_clean
            else:
                loss = args.adv_weight * loss_adv

            loss.backward()
            opt.step()

            loss_sum += loss.item() * x.size(0)
            n += x.size(0)

        sched.step()
        train_loss = loss_sum / max(n, 1)
        lr = opt.param_groups[0]["lr"]

        val_loss, acc_nat = eval_clean(model, val_loader)

        acc_linf = float("nan")
        acc_l2 = float("nan")
        agg = float("nan")
        if args.eval_every > 0 and (epoch % args.eval_every == 0):
            acc_linf, acc_l2 = eval_robust(
                model, val_loader,
                eps_linf=args.eps_linf, eps_l2=args.eps_l2,
                steps_linf=args.eval_steps_linf, steps_l2=args.eval_steps_l2
            )
            agg = acc_linf + acc_l2

            if args.save_best and agg > best_agg:
                best_agg = agg
                model.save(args.model_out)
                print(f"  -> NEW BEST saved to {args.model_out} (best agg={best_agg:.2f})")

        dt = time.time() - t0
        print(f"[PGD-{args.norm} epoch {epoch:03d}/{args.epochs}] lr={lr:.5f} loss={train_loss:.4f} | nat={acc_nat:.2f} | pgdLinf={acc_linf:.2f} | pgdL2={acc_l2:.2f} | agg={agg:.2f} | {dt:.1f}s")

        logger.log({
            "epoch": epoch,
            "lr": lr,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "acc_nat": acc_nat,
            "acc_pgdlinf": acc_linf,
            "acc_pgdl2": acc_l2,
            "agg": agg,
            "mode": f"pgd_{args.norm}",
        })

if __name__ == "__main__":
    main()
