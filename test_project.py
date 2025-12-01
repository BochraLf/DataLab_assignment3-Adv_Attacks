# test_project.py
from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from typing import Optional

import torch
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from data import make_loaders
from models import build_model
from attacks import AttackConfig, make_attack
from metrics import evaluate
from utils import Normalizer, EarlyStopping, ensure_dir, save_json, set_seed


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    optimizer: optim.Optimizer,
    normalizer: Optional[torch.nn.Module],
    attack_name: str,
    atk_cfg: AttackConfig,
) -> dict:
    model.train()
    loss_sum = 0.0
    clean_ok = 0
    adv_ok = 0
    total = 0

    attack_fn = None
    if attack_name not in ("none", "clean", "off"):
        attack_fn = make_attack(attack_name, model, atk_cfg, normalizer=normalizer)

    pbar = tqdm(loader, desc=f"train ({attack_name})", leave=False)
    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # craft adversarial batch if requested
        if attack_fn is not None:
            # IMPORTANT: grads ON pour l'attaque
            with torch.enable_grad():
                x_in = attack_fn(x, y)
        else:
            x_in = x

        optimizer.zero_grad(set_to_none=True)
        logits = model(normalizer(x_in) if normalizer is not None else x_in)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            loss_sum += loss.item() * x.size(0)
            adv_ok += (logits.argmax(1) == y).sum().item()
            if attack_fn is not None:
                clean_logits = model(normalizer(x) if normalizer is not None else x)
                clean_ok += (clean_logits.argmax(1) == y).sum().item()
            total += x.size(0)

        pbar.set_postfix(loss=loss_sum / max(total, 1), adv_acc=adv_ok / max(total, 1))

    out = {
        "train_loss": loss_sum / max(total, 1),
        "train_adv_acc": adv_ok / max(total, 1),
    }
    if attack_fn is not None:
        out["train_clean_acc"] = clean_ok / max(total, 1)
    return out


def cmd_train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Using device:", device)

    ensure_dir(args.out)
    save_json(vars(args), os.path.join(args.out, "args.json"))

    train_loader, test_loader = make_loaders(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root)

    model = build_model(args.model).to(device)

    normalizer = Normalizer() if args.normalize else None
    if normalizer is not None:
        normalizer = normalizer.to(device)

    opt = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.MultiStepLR(opt, milestones=[args.m1, args.m2], gamma=args.gamma)

    atk_cfg = AttackConfig(
        eps=args.eps,
        steps=args.steps,
        alpha=args.alpha,
        random_start=not args.no_random_start,
        # extras
        sigma=args.sigma,
        K=args.K,
        c=args.c,
        cw_lr=args.cw_lr,
        cw_steps=args.cw_steps,
        cw_binary_steps=args.cw_bin_steps,
        kappa=args.kappa,
        targeted=args.targeted,
        target_class=args.target_class,
        feature_layer=args.feature_layer,
        feature_steps=args.feature_steps,
        pra_steps=args.pra_steps,
    )

    # early stopping (sur val loss clean)
    stopper = EarlyStopping(patience=args.patience, min_delta=args.min_delta, mode="min") if args.early_stop else None

    best_clean = -1.0
    best_path = os.path.join(args.out, "best.pth")

    for epoch in range(1, args.epochs + 1):
        tr = train_one_epoch(
            model=model,
            loader=train_loader,
            device=device,
            optimizer=opt,
            normalizer=normalizer,
            attack_name=args.adv,
            atk_cfg=atk_cfg,
        )
        scheduler.step()

        # eval clean + robust (même attaque que --adv, sauf si none)
        atk_eval = None
        if args.adv not in ("none", "clean", "off"):
            atk_eval = make_attack(args.adv, model, atk_cfg, normalizer=normalizer)

        ev = evaluate(model, test_loader, device=device, attack_fn=atk_eval, normalizer=normalizer, max_batches=args.eval_batches)

        print(
            f"Epoch {epoch:02d} | "
            f"train loss {tr['train_loss']:.4f} | "
            f"clean acc {ev.clean_acc*100:.2f}% | "
            + (f"adv acc {ev.adv_acc*100:.2f}% | " if ev.adv_acc is not None else "")
            + f"clean loss {ev.clean_loss:.4f}"
        )

        # save best on clean acc
        if ev.clean_acc > best_clean:
            best_clean = ev.clean_acc
            torch.save(
                {
                    "model": args.model,
                    "state_dict": model.state_dict(),
                    "normalize": args.normalize,
                    "epoch": epoch,
                    "best_clean_acc": best_clean,
                    "attack_cfg": asdict(atk_cfg),
                },
                best_path,
            )

        # early stopping on clean loss
        if stopper is not None and stopper.step(ev.clean_loss):
            print("⛔ Early stopping triggered.")
            break

    # always save last
    last_path = os.path.join(args.out, "last.pth")
    torch.save(
        {
            "model": args.model,
            "state_dict": model.state_dict(),
            "normalize": args.normalize,
            "epoch": epoch,
            "best_clean_acc": best_clean,
            "attack_cfg": asdict(atk_cfg),
        },
        last_path,
    )
    print("Saved:", best_path)
    print("Saved:", last_path)

    # export_default: copie un state_dict pur (souvent attendu par les scripts)
    if args.export_default:
        torch.save(model.state_dict(), "default_model.pth")
        torch.save(model.state_dict(), os.path.join(args.out, "default_model.pth"))
        print("Exported default_model.pth (cwd + out/)")


def cmd_eval(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Using device:", device)

    train_loader, test_loader = make_loaders(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root)

    ckpt = torch.load(args.ckpt, map_location=device)

    model_name = ckpt.get("model", args.model)
    model = build_model(model_name).to(device)
    model.load_state_dict(ckpt["state_dict"] if "state_dict" in ckpt else ckpt)
    model.eval()

    normalize_flag = ckpt.get("normalize", args.normalize)
    normalizer = Normalizer().to(device) if normalize_flag else None

    atk_cfg = AttackConfig(eps=args.eps, steps=args.steps, alpha=args.alpha, random_start=not args.no_random_start)
    atk = None
    if args.adv not in ("none", "clean", "off"):
        atk = make_attack(args.adv, model, atk_cfg, normalizer=normalizer)

    ev = evaluate(model, test_loader, device=device, attack_fn=atk, normalizer=normalizer, max_batches=args.eval_batches)
    print(f"Clean acc: {ev.clean_acc*100:.2f}% | Clean loss: {ev.clean_loss:.4f}")
    if ev.adv_acc is not None:
        print(f"Adv ({args.adv}) acc: {ev.adv_acc*100:.2f}%  (eps={args.eps}, steps={args.steps})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    # shared
    def add_shared(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--data_root", type=str, default="./data")
        sp.add_argument("--batch_size", type=int, default=128)
        sp.add_argument("--workers", type=int, default=2)
        sp.add_argument("--cpu", action="store_true")

        sp.add_argument("--model", type=str, default="basiccnn", choices=["basiccnn", "lenet5"])
        sp.add_argument("--normalize", action="store_true", help="Apply CIFAR normalization inside forward (recommended if you trained that way).")

        sp.add_argument("--adv", type=str, default="none", help="none|fgsm|pgd|dpgd|cw|feature|pra")
        sp.add_argument("--eps", type=float, default=8/255)
        sp.add_argument("--steps", type=int, default=10)
        sp.add_argument("--alpha", type=float, default=None)
        sp.add_argument("--no_random_start", action="store_true")
        sp.add_argument("--eval_batches", type=int, default=None)

    # train
    tr = sub.add_parser("train")
    add_shared(tr)
    tr.add_argument("--out", type=str, required=True)
    tr.add_argument("--epochs", type=int, default=20)
    tr.add_argument("--lr", type=float, default=0.01)
    tr.add_argument("--weight_decay", type=float, default=5e-4)
    tr.add_argument("--m1", type=int, default=10)
    tr.add_argument("--m2", type=int, default=15)
    tr.add_argument("--gamma", type=float, default=0.1)

    tr.add_argument("--seed", type=int, default=0)

    tr.add_argument("--early_stop", action="store_true")
    tr.add_argument("--patience", type=int, default=3)
    tr.add_argument("--min_delta", type=float, default=0.0)

    tr.add_argument("--export_default", action="store_true")

    # extra attack args
    tr.add_argument("--sigma", type=float, default=0.1)
    tr.add_argument("--K", type=int, default=5)

    tr.add_argument("--c", type=float, default=1e-2)
    tr.add_argument("--cw_lr", type=float, default=1e-2)
    tr.add_argument("--cw_steps", type=int, default=300)
    tr.add_argument("--cw_bin_steps", type=int, default=5)
    tr.add_argument("--kappa", type=float, default=0.0)
    tr.add_argument("--targeted", action="store_true")
    tr.add_argument("--target_class", type=int, default=None)

    tr.add_argument("--feature_layer", type=str, default="fc2")
    tr.add_argument("--feature_steps", type=int, default=12)

    tr.add_argument("--pra_steps", type=int, default=10)

    # eval
    ev = sub.add_parser("eval")
    add_shared(ev)
    ev.add_argument("--ckpt", type=str, required=True)

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        raise RuntimeError("unknown command")


if __name__ == "__main__":
    main()
