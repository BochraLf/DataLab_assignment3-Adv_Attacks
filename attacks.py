# attacks.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Dict, Any

import torch
import torch.nn.functional as F


@dataclass
class AttackConfig:
    eps: float = 8/255
    steps: int = 10
    alpha: Optional[float] = None          # si None -> eps/4
    random_start: bool = True

    # DPGD / smoothing
    sigma: float = 0.1
    K: int = 5

    # C&W
    c: float = 1e-2
    cw_lr: float = 1e-2
    cw_steps: int = 300
    cw_binary_steps: int = 5
    kappa: float = 0.0
    targeted: bool = False
    target_class: Optional[int] = None

    # FeatureAttack
    feature_layer: str = "fc2"  # "conv1", "conv2", "fc1", "fc2", "fc3"
    feature_steps: int = 12

    # PRA
    pra_steps: int = 10


def clamp_01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


def _forward(model: torch.nn.Module, x: torch.Tensor, normalizer: Optional[torch.nn.Module]) -> torch.Tensor:
    if normalizer is not None:
        x = normalizer(x)
    return model(x)


@torch.no_grad()
def _restore_mode(model: torch.nn.Module, was_training: bool) -> None:
    model.train(was_training)


def fgsm_linf(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: AttackConfig,
    normalizer: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    x_adv = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = _forward(model, x_adv, normalizer)
        loss = F.cross_entropy(logits, y)
        (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

    x_adv = x_adv.detach() + cfg.eps * g.sign()
    x_adv = clamp_01(x_adv)
    _restore_mode(model, was_training)
    return x_adv.detach()


def pgd_linf(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: AttackConfig,
    normalizer: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    was_training = model.training
    model.eval()

    eps = float(cfg.eps)
    steps = int(cfg.steps)
    alpha = float(cfg.alpha) if cfg.alpha is not None else (eps / 4.0)

    x0 = x.detach()
    x_adv = x0.clone()

    if cfg.random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = clamp_01(x_adv)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = _forward(model, x_adv, normalizer)
            loss = F.cross_entropy(logits, y)
            (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

        x_adv = x_adv.detach() + alpha * g.sign()
        delta = torch.clamp(x_adv - x0, min=-eps, max=eps)
        x_adv = clamp_01(x0 + delta)

    _restore_mode(model, was_training)
    return x_adv.detach()


def dpgd_linf(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: AttackConfig,
    normalizer: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    """
    Directional PGD: moyenne des gradients sous bruit gaussien (comme ton notebook),
    mais implémenté proprement (autograd.grad + pas de grad parasites).
    """
    was_training = model.training
    model.eval()

    eps = float(cfg.eps)
    steps = int(cfg.steps)
    alpha = float(cfg.alpha) if cfg.alpha is not None else (eps / 4.0)
    sigma = float(cfg.sigma)
    K = int(cfg.K)

    x0 = x.detach()
    x_adv = x0.clone()

    if cfg.random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = clamp_01(x_adv)

    for _ in range(steps):
        grad_acc = torch.zeros_like(x_adv)
        for _k in range(K):
            noise = sigma * torch.randn_like(x_adv)
            noisy = (x_adv + noise).detach().requires_grad_(True)
            with torch.enable_grad():
                logits = _forward(model, noisy, normalizer)
                loss = F.cross_entropy(logits, y)
                (g,) = torch.autograd.grad(loss, noisy, retain_graph=False, create_graph=False)
            grad_acc += g.detach()

        g = grad_acc / max(K, 1)
        x_adv = x_adv + alpha * g.sign()
        delta = torch.clamp(x_adv - x0, min=-eps, max=eps)
        x_adv = clamp_01(x0 + delta)

    _restore_mode(model, was_training)
    return x_adv.detach()


def _get_named_module(model: torch.nn.Module, name: str) -> torch.nn.Module:
    # cherche par attribut direct (conv1, conv2, fc2, etc.)
    if hasattr(model, name):
        return getattr(model, name)
    # sinon cherche dans named_modules()
    for n, m in model.named_modules():
        if n == name:
            return m
    raise ValueError(f"Layer '{name}' not found in model. Available: {[n for n,_ in model.named_modules()]}")


def feature_attack(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: AttackConfig,
    normalizer: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    """
    Feature attack: maximise ||feat(x_adv)-feat(x)||_2 sur un layer choisi.
    (On ne dépend pas du label pour la loss, mais on garde y pour signature compatible.)
    """
    was_training = model.training
    model.eval()

    eps = float(cfg.eps)
    steps = int(cfg.feature_steps)
    alpha = float(cfg.alpha) if cfg.alpha is not None else (eps / 8.0)

    store: Dict[str, torch.Tensor] = {}

    layer = _get_named_module(model, cfg.feature_layer)

    def hook_fn(_module, _inp, out):
        store["feat"] = out

    handle = layer.register_forward_hook(hook_fn)

    x0 = x.detach()
    # features clean
    with torch.no_grad():
        _ = _forward(model, x0, normalizer)
        f0 = store["feat"].detach().clone()

    x_adv = x0.clone()
    if cfg.random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = clamp_01(x_adv)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)
        with torch.enable_grad():
            _ = _forward(model, x_adv, normalizer)
            f = store["feat"]
            # on veut maximiser dist => minimiser -dist
            loss = -torch.norm((f - f0).view(f.size(0), -1), p=2, dim=1).mean()
            (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

        x_adv = x_adv.detach() + alpha * g.sign()
        delta = torch.clamp(x_adv - x0, min=-eps, max=eps)
        x_adv = clamp_01(x0 + delta)

    handle.remove()
    _restore_mode(model, was_training)
    return x_adv.detach()


def pra_attack(
    model: torch.nn.Module,
    preprocess: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: AttackConfig,
    normalizer: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    """
    Perturb-and-Recover Attack avec straight-through gradient sur preprocess.
    preprocess est appliqué en forward, mais le gradient remonte ~ identité.
    """
    was_training = model.training
    model.eval()

    eps = float(cfg.eps)
    steps = int(cfg.pra_steps)
    alpha = float(cfg.alpha) if cfg.alpha is not None else (eps / 4.0)

    x0 = x.detach()
    x_adv = x0.clone()

    if cfg.random_start:
        x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
        x_adv = clamp_01(x_adv)

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)

        with torch.no_grad():
            x_proc = preprocess(x_adv.detach())
        # straight-through : forward = preprocess(x_adv), backward = identité
        x_proc_st = x_proc + (x_adv - x_adv.detach())

        with torch.enable_grad():
            logits = _forward(model, x_proc_st, normalizer)
            loss = F.cross_entropy(logits, y)
            (g,) = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)

        x_adv = x_adv.detach() + alpha * g.sign()
        delta = torch.clamp(x_adv - x0, min=-eps, max=eps)
        x_adv = clamp_01(x0 + delta)

    _restore_mode(model, was_training)
    return x_adv.detach()


def cw_l2(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    cfg: AttackConfig,
    normalizer: Optional[torch.nn.Module] = None,
) -> torch.Tensor:
    """
    Carlini & Wagner L2 (mini version robuste) : support batch + binary search sur c.
    - Si cfg.targeted=True : nécessite cfg.target_class (int).
    - Sinon : attaque untargeted (fait juste "pas la vraie classe").
    """
    was_training = model.training
    model.eval()

    device = x.device
    x0 = x.detach()
    batch = x0.size(0)

    # tanh-space init
    clip_eps = 1e-6
    x_t = (x0 * 2.0 - 1.0).clamp(-1 + clip_eps, 1 - clip_eps)
    w0 = 0.5 * torch.log((1 + x_t) / (1 - x_t))  # atanh

    # binary search bounds for c (par sample)
    lower = torch.zeros(batch, device=device)
    upper = torch.full((batch,), 1e10, device=device)
    const = torch.full((batch,), float(cfg.c), device=device)

    best_l2 = torch.full((batch,), float("inf"), device=device)
    best_adv = x0.clone()

    kappa = float(cfg.kappa)
    steps = int(cfg.cw_steps)
    lr = float(cfg.cw_lr)
    bin_steps = int(cfg.cw_binary_steps)

    if cfg.targeted:
        if cfg.target_class is None:
            raise ValueError("CW targeted requires cfg.target_class")
        t = torch.full((batch,), int(cfg.target_class), device=device, dtype=torch.long)
    else:
        t = y.detach()

    for _bs in range(bin_steps):
        w = w0.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([w], lr=lr)

        cur_best_l2 = torch.full((batch,), float("inf"), device=device)
        cur_best_adv = x0.clone()

        for _it in range(steps):
            adv = 0.5 * (torch.tanh(w) + 1.0)  # [0,1]
            logits = _forward(model, adv, normalizer)

            # L2^2
            l2 = torch.sum((adv - x0) ** 2, dim=(1, 2, 3))

            # f(x') sur logits
            # targeted: max(max_{i!=t} z_i - z_t, -kappa)
            # untargeted: max(z_y - max_{i!=y} z_i, -kappa)  (puis clamp)
            num_classes = logits.size(1)

            # logits de la classe t (targeted) ou vraie classe (untargeted)
            z_t = logits.gather(1, t.view(-1, 1)).squeeze(1)

            mask = torch.ones((batch, num_classes), device=device, dtype=torch.bool)
            mask.scatter_(1, t.view(-1, 1), False)
            z_other = logits.masked_fill(~mask, -1e10).max(dim=1).values

            if cfg.targeted:
                f = torch.clamp(z_other - z_t, min=-kappa)  # veut <= -kappa
            else:
                f = torch.clamp(z_t - z_other, min=-kappa)  # veut <= -kappa (donc z_true <= z_other)

            # loss = l2 + c*f (on somme batch)
            loss = (l2 + const * f).sum()

            opt.zero_grad()
            loss.backward()
            opt.step()

            with torch.no_grad():
                preds = logits.argmax(dim=1)
                success = (preds == t) if cfg.targeted else (preds != y)
                for i in range(batch):
                    if success[i] and l2[i] < cur_best_l2[i]:
                        cur_best_l2[i] = l2[i]
                        cur_best_adv[i] = adv[i].detach()
                    if success[i] and l2[i] < best_l2[i]:
                        best_l2[i] = l2[i]
                        best_adv[i] = adv[i].detach()

        # update c bounds
        with torch.no_grad():
            success = torch.isfinite(cur_best_l2)
            for i in range(batch):
                if success[i]:
                    upper[i] = torch.minimum(upper[i], const[i])
                    if upper[i] < 1e9:
                        const[i] = (lower[i] + upper[i]) / 2
                else:
                    lower[i] = torch.maximum(lower[i], const[i])
                    if upper[i] < 1e9:
                        const[i] = (lower[i] + upper[i]) / 2
                    else:
                        const[i] = const[i] * 10.0

    _restore_mode(model, was_training)
    return best_adv.detach()


def make_attack(
    name: str,
    model: torch.nn.Module,
    cfg: AttackConfig,
    normalizer: Optional[torch.nn.Module] = None,
    preprocess: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    name = (name or "none").lower()
    if name in ("none", "clean", "no", "off"):
        return lambda x, y: x
    if name == "fgsm":
        return lambda x, y: fgsm_linf(model, x, y, cfg, normalizer=normalizer)
    if name == "pgd":
        return lambda x, y: pgd_linf(model, x, y, cfg, normalizer=normalizer)
    if name == "dpgd":
        return lambda x, y: dpgd_linf(model, x, y, cfg, normalizer=normalizer)
    if name in ("feature", "feat", "featureattack"):
        return lambda x, y: feature_attack(model, x, y, cfg, normalizer=normalizer)
    if name in ("pra", "perturb-and-recover"):
        if preprocess is None:
            # default preprocess: petit blur (différentiable ou non selon usage)
            def _pre(x: torch.Tensor) -> torch.Tensor:
                # blur simple via avg pool
                return F.avg_pool2d(x, kernel_size=2, stride=1, padding=1)[:, :, : x.size(2), : x.size(3)]
            preprocess = _pre
        return lambda x, y: pra_attack(model, preprocess, x, y, cfg, normalizer=normalizer)
    if name in ("cw", "cwl2", "c&w"):
        return lambda x, y: cw_l2(model, x, y, cfg, normalizer=normalizer)
    raise ValueError(f"Unknown attack '{name}'. Choose among: none, fgsm, pgd, dpgd, cw, feature, pra")
