# attacks.py
import torch
import torch.nn.functional as F


@torch.no_grad()
def _clamp01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)


def fgsm_attack(model, x, y, eps: float) -> torch.Tensor:
    """
    FGSM (untargeted) sous contrainte L_inf, images supposées dans [0,1].
    Hypothèse: model(x) renvoie des log-probas (log_softmax), donc perte NLL.
    """
    x_adv = x.detach().clone().requires_grad_(True)
    loss = F.nll_loss(model(x_adv), y)
    grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]
    x_adv = x_adv.detach() + eps * grad.sign()
    return _clamp01(x_adv)


def pgd_linf_attack(model, x, y, eps: float, alpha: float, steps: int, random_start: bool = True) -> torch.Tensor:
    """
    PGD (untargeted) L_inf : projection sur B_inf(x, eps) et clamp dans [0,1].
    """
    x0 = x.detach()

    if random_start:
        x_adv = x0 + torch.empty_like(x0).uniform_(-eps, eps)
        x_adv = _clamp01(x_adv)
    else:
        x_adv = x0.clone()

    for _ in range(steps):
        x_adv.requires_grad_(True)
        loss = F.nll_loss(model(x_adv), y)
        grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]

        x_adv = x_adv.detach() + alpha * grad.sign()

        # projection sur la boule L_inf centrée en x0
        x_adv = torch.max(torch.min(x_adv, x0 + eps), x0 - eps)
        x_adv = _clamp01(x_adv)

    return x_adv.detach()
