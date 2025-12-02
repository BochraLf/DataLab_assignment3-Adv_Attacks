# attacks.py
from __future__ import annotations
import torch
import torch.nn.functional as F

def _clamp01(x: torch.Tensor) -> torch.Tensor:
    return x.clamp(0.0, 1.0)

def _l2_norm(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.size(0), -1).norm(p=2, dim=1)

@torch.enable_grad()
def fgsm_linf(model, x, y, eps: float, random_start: bool = False):
    """
    FGSM (L∞). Attaque sur pixels [0,1] (ton modèle normalize en interne).
    """
    was_training = model.training
    model.eval()

    x0 = x.detach()
    if random_start:
        x_adv = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1)
    else:
        x_adv = x0.clone()

    x_adv = x_adv.detach().requires_grad_(True)
    loss = F.cross_entropy(model(x_adv), y)
    (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

    x_adv = x_adv.detach() + eps * g.sign()
    delta = torch.clamp(x_adv - x0, -eps, eps)
    x_adv = _clamp01(x0 + delta)

    if was_training:
        model.train()
    return x_adv.detach()

@torch.enable_grad()
def pgd_linf(model, x, y, eps: float, steps: int, alpha: float, random_start: bool = True):
    was_training = model.training
    model.eval()

    x0 = x.detach()
    if random_start:
        x_adv = (x0 + torch.empty_like(x0).uniform_(-eps, eps)).clamp(0, 1)
    else:
        x_adv = x0.clone()

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)
        x_adv = x_adv.detach() + alpha * g.sign()
        delta = torch.clamp(x_adv - x0, -eps, eps)
        x_adv = _clamp01(x0 + delta)

    if was_training:
        model.train()
    return x_adv.detach()

@torch.enable_grad()
def pgd_l2(model, x, y, eps: float, steps: int, alpha: float, random_start: bool = True):
    was_training = model.training
    model.eval()

    x0 = x.detach()
    x_adv = x0.clone()

    if random_start:
        r = torch.randn_like(x_adv)
        r = r / (_l2_norm(r).view(-1,1,1,1) + 1e-12)
        rad = torch.rand(x_adv.size(0), device=x_adv.device).view(-1,1,1,1)
        x_adv = (x_adv + eps * rad * r).clamp(0, 1)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(x_adv), y)
        (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

        g_norm = _l2_norm(g).view(-1,1,1,1) + 1e-12
        x_adv = x_adv.detach() + alpha * (g / g_norm)

        d = x_adv - x0
        d_norm = _l2_norm(d).view(-1,1,1,1) + 1e-12
        factor = torch.minimum(torch.ones_like(d_norm), eps / d_norm)
        x_adv = (x0 + d * factor).clamp(0, 1)

    if was_training:
        model.train()
    return x_adv.detach()
