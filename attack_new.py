import torch
import torch.nn as nn
import torch.optim as optim


def _arctanh(x, eps=1e-6):
    x = torch.clamp(x, -1 + eps, 1 - eps)
    return 0.5 * torch.log((1 + x) / (1 - x))


def cw_l2_attack(
    model,
    x,
    y,
    c=1e-3,
    steps=1000,
    lr=0.01,
    targeted=False
):
    """
    Carlini & Wagner L2 attack
    Args:
        model: PyTorch model
        x: input tensor (N, C, H, W) in [0,1]
        y: labels (N,)
        c: weight for f(x_adv)
        steps: optimizer steps
        lr: Adam learning rate
        targeted: True for targeted attack
    """
    model.eval()
    device = x.device

    # Convert x in [0,1] to w in R using inverse tanh
    x_clamped = torch.clamp(x, 0, 1)
    x_tanh = (x_clamped * 2) - 1
    w = _arctanh(x_tanh).detach()
    w.requires_grad_(True)

    optimizer = optim.Adam([w], lr=lr)

    # One-hot labels
    logits0 = model(x)
    num_classes = logits0.shape[1]
    y_onehot = torch.zeros_like(logits0).scatter_(1, y.unsqueeze(1), 1)

    def f(logits):
        correct = (logits * y_onehot).sum(dim=1) # logit of correct class
        other = (logits + 1e4 * y_onehot).min(dim=1).values if targeted else \
                (logits - 1e4 * y_onehot).max(dim=1).values # highest other logit, depending on targeted or not

        if targeted:
            # target label should be highest
            return torch.clamp(other - correct, min=0)
        else:
            # true label should NOT be highest
            return torch.clamp(correct - other, min=0)

    for _ in range(steps):
        optimizer.zero_grad()

        # Reparametrization
        x_adv = 0.5 * (torch.tanh(w) + 1)

        # Loss terms
        l2 = (x_adv - x).pow(2).view(x.size(0), -1).sum(dim=1)
        outputs = model(x_adv)
        f_loss = f(outputs)

        loss = (l2 + c * f_loss).sum()
        loss.backward()
        optimizer.step()

    # Return adversarial example
    x_adv = 0.5 * (torch.tanh(w) + 1)
    return x_adv.detach()
