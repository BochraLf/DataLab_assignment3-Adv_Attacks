# metrics.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F


@dataclass
class EvalResult:
    n: int
    clean_loss: float
    clean_acc: float
    adv_acc: Optional[float] = None


def evaluate(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    attack_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
    normalizer: Optional[torch.nn.Module] = None,
    max_batches: Optional[int] = None,
) -> EvalResult:
    model.eval()
    total = 0
    loss_sum = 0.0
    clean_ok = 0
    adv_ok = 0

    for b, (x, y) in enumerate(loader):
        if max_batches is not None and b >= max_batches:
            break

        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        # ---- clean pass (no grad) ----
        with torch.no_grad():
            logits = model(normalizer(x) if normalizer is not None else x)
            loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
            clean_ok += (logits.argmax(1) == y).sum().item()
            total += x.size(0)

        # ---- adv pass (need grad only to CRAFT x_adv) ----
        if attack_fn is not None:
            with torch.enable_grad():
                x_adv = attack_fn(x, y)
            with torch.no_grad():
                adv_logits = model(normalizer(x_adv) if normalizer is not None else x_adv)
                adv_ok += (adv_logits.argmax(1) == y).sum().item()

    clean_loss = loss_sum / max(total, 1)
    clean_acc = clean_ok / max(total, 1)
    adv_acc = None if attack_fn is None else (adv_ok / max(total, 1))
    return EvalResult(n=total, clean_loss=clean_loss, clean_acc=clean_acc, adv_acc=adv_acc)
