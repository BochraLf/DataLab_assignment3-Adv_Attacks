#!/usr/bin/env python3
import os
import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data
import torchvision
import torchvision.transforms as transforms


use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")


# -------------------------
# Model
# -------------------------
class Net(nn.Module):
    model_file = "models/default_model.pth"
    """This file will be loaded to test your model on the platform."""

    def __init__(self):
        super().__init__()
        # Basic Architecture: (Conv+MaxPool+Conv+FC+FC+FC)
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        # the template uses NLLLoss, so output log-probs
        return F.log_softmax(x, dim=1)

    def save(self, model_file):
        os.makedirs(os.path.dirname(model_file), exist_ok=True)
        torch.save(self.state_dict(), model_file)

    def load(self, model_file):
        self.load_state_dict(torch.load(model_file, map_location=device))

    def load_for_testing(self, project_dir="./"):
        """Called by the platform to init weights for testing."""
        self.load(os.path.join(project_dir, Net.model_file))


# -------------------------
# Data helpers
# -------------------------
def get_train_loader(dataset, valid_size=1024, batch_size=32, num_workers=2):
    indices = list(range(len(dataset)))
    train_sampler = torch.utils.data.SubsetRandomSampler(indices[valid_size:])
    return torch.utils.data.DataLoader(
        dataset, sampler=train_sampler, batch_size=batch_size,
        num_workers=num_workers, pin_memory=use_cuda
    )

def get_validation_loader(dataset, valid_size=1024, batch_size=256, num_workers=2):
    indices = list(range(len(dataset)))
    valid_sampler = torch.utils.data.SubsetRandomSampler(indices[:valid_size])
    return torch.utils.data.DataLoader(
        dataset, sampler=valid_sampler, batch_size=batch_size,
        num_workers=num_workers, pin_memory=use_cuda
    )


# -------------------------
# Attacks (FGSM / PGD)
# -------------------------
def _clamp01(x: torch.Tensor) -> torch.Tensor:
    return torch.clamp(x, 0.0, 1.0)

@torch.no_grad()
def _project_linf(x_adv, x0, eps):
    delta = torch.clamp(x_adv - x0, min=-eps, max=eps)
    return _clamp01(x0 + delta)

def fgsm_attack(model, x, y, eps, criterion):
    """
    Untargeted FGSM (Linf): x_adv = x + eps * sign(grad_x loss)
    """
    x0 = x.detach()
    x_adv = x0.clone().detach().requires_grad_(True)

    model.zero_grad(set_to_none=True)
    out = model(x_adv)
    loss = criterion(out, y)

    grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
    x_adv = x_adv.detach() + eps * grad.sign()
    x_adv = _clamp01(x_adv)
    return x_adv.detach()

def pgd_attack(model, x, y, eps, alpha, steps, criterion, random_start=True):
    """
    Untargeted PGD (Linf):
      x_{t+1} = Proj_{||.||inf<=eps}( x_t + alpha * sign(grad_x loss) )
    """
    x0 = x.detach()

    if random_start:
        x_adv = x0 + torch.empty_like(x0).uniform_(-eps, eps)
        x_adv = _clamp01(x_adv)
    else:
        x_adv = x0.clone()

    for _ in range(steps):
        x_adv = x_adv.detach().requires_grad_(True)

        model.zero_grad(set_to_none=True)
        out = model(x_adv)
        loss = criterion(out, y)

        grad = torch.autograd.grad(loss, x_adv, retain_graph=False, create_graph=False)[0]
        with torch.no_grad():
            x_adv = x_adv + alpha * grad.sign()
            x_adv = _project_linf(x_adv, x0, eps)

    return x_adv.detach()

def make_adversarial_examples(model, x, y, attack, eps, alpha, pgd_steps, criterion, random_start=True):
    # Important: many people generate adversarial examples in eval mode
    was_training = model.training
    model.eval()

    if attack == "fgsm":
        x_adv = fgsm_attack(model, x, y, eps, criterion)
    elif attack == "pgd":
        x_adv = pgd_attack(model, x, y, eps, alpha, pgd_steps, criterion, random_start=random_start)
    else:
        raise ValueError(f"Unknown attack '{attack}'")

    if was_training:
        model.train()
    return x_adv


# -------------------------
# Eval
# -------------------------
@torch.no_grad()
def test_natural(model, loader):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        pred = out.argmax(dim=1)
        total += y.size(0)
        correct += (pred == y).sum().item()
    return 100.0 * correct / max(total, 1)

def test_robust(model, loader, attack, eps, alpha, pgd_steps, random_start=True):
    model.eval()
    criterion = nn.NLLLoss()

    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)

        x_adv = make_adversarial_examples(
            model, x, y,
            attack=attack, eps=eps, alpha=alpha, pgd_steps=pgd_steps,
            criterion=criterion, random_start=random_start
        )

        with torch.no_grad():
            out = model(x_adv)
            pred = out.argmax(dim=1)
            total += y.size(0)
            correct += (pred == y).sum().item()

    return 100.0 * correct / max(total, 1)


# -------------------------
# Train (optionally adversarial)
# -------------------------
def train_one_epoch(model, train_loader, optimizer, adv_train, attack, eps, alpha, pgd_steps, adv_ratio, random_start, smooth_train=False, sigma=0.05):
    model.train()
    criterion = nn.NLLLoss()

    running_loss = 0.0
    num_batches = 0

    for x, y in train_loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad(set_to_none=True)

        if smooth_train:
            noise = torch.randn_like(x) * sigma
            x = x + noise

        if adv_train:
            x_adv = make_adversarial_examples(
                model, x, y,
                attack=attack, eps=eps, alpha=alpha, pgd_steps=pgd_steps,
                criterion=criterion, random_start=random_start
            )

            # mix clean + adv (optionnel). adv_ratio=1 => full adversarial training
            if adv_ratio < 1.0:
                out_clean = model(x)
                out_adv = model(x_adv)
                loss = (1.0 - adv_ratio) * criterion(out_clean, y) + adv_ratio * criterion(out_adv, y)
            else:
                out_adv = model(x_adv)
                loss = criterion(out_adv, y)
        else:
            out = model(x)
            loss = criterion(out, y)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        num_batches += 1

    return running_loss / max(num_batches, 1)


def main():
    parser = argparse.ArgumentParser()

    # I/O
    parser.add_argument("--model-file", default=Net.model_file,
                        help=f"Path to model weights. WARNING: the platform loads {Net.model_file}.")
    parser.add_argument("-f", "--force-train", action="store_true",
                        help="Force training even if model file already exists.")
    
    # Randomized smoothing
    parser.add_argument("--smooth-train", action="store_true",
                        help="Enable randomized smoothing during training.")
    parser.add_argument("--sigma", type=float, default=0.05,
                        help="Standard deviation of Gaussian noise for randomized smoothing.")

    # Training
    parser.add_argument("-e", "--num-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--valid-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--momentum", type=float, default=0.9)

    # Adversarial training / eval
    parser.add_argument("--adv-train", action="store_true", help="Enable adversarial training.")
    parser.add_argument("--attack", choices=["fgsm", "pgd"], default="pgd")
    parser.add_argument("--eps", type=float, default=8/255, help="Linf eps, e.g. 8/255 for CIFAR-10.")
    parser.add_argument("--alpha", type=float, default=2/255, help="PGD step size, e.g. 2/255.")
    parser.add_argument("--pgd-steps", type=int, default=7)
    parser.add_argument("--random-start", action="store_true", help="PGD random start.")
    parser.add_argument("--adv-ratio", type=float, default=1.0,
                        help="Mixing ratio between clean and adv loss (1.0 = only adv).")

    parser.add_argument("--eval-robust", action="store_true",
                        help="Evaluate robust accuracy on validation after each epoch.")
    parser.add_argument("--save-best", action="store_true", default=True,
                        help="Save best checkpoint (enabled by default).")
    parser.add_argument("--best-criterion", choices=["natural", "robust"], default=None,
                        help="Which metric decides the 'best' model. Default: robust if --eval-robust else natural.")

    args = parser.parse_args()

    # Decide best criterion default
    best_criterion = args.best_criterion
    if best_criterion is None:
        best_criterion = "robust" if args.eval_robust else "natural"

    # Create model
    net = Net().to(device)

    # If no training needed
    if os.path.exists(args.model_file) and not args.force_train:
        print(f"Testing with model from '{args.model_file}'.")
        net.load(args.model_file)

        transform = transforms.Compose([transforms.ToTensor()])
        cifar = torchvision.datasets.CIFAR10("./data/", download=True, transform=transform)
        valid_loader = get_validation_loader(cifar, valid_size=args.valid_size, batch_size=256)

        acc_nat = test_natural(net, valid_loader)
        print(f"Model natural accuracy (valid): {acc_nat:.2f}")

        if args.eval_robust:
            acc_rob = test_robust(net, valid_loader, args.attack, args.eps, args.alpha, args.pgd_steps, args.random_start)
            print(f"Model robust accuracy (valid, {args.attack}): {acc_rob:.2f}")

        if args.model_file != Net.model_file:
            print(f"Warning: '{args.model_file}' is not the default model file; "
                  f"the platform loads '{Net.model_file}'.")
        return

    # Training path
    print("Training model")
    print("Target weights file:", args.model_file)
    print("Device:", device)

    train_transform = transforms.Compose([transforms.ToTensor()])
    cifar = torchvision.datasets.CIFAR10("./data/", download=True, transform=train_transform)

    train_loader = get_train_loader(cifar, valid_size=args.valid_size, batch_size=args.batch_size)
    valid_loader = get_validation_loader(cifar, valid_size=args.valid_size, batch_size=256)

    optimizer = optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum)

    best_score = -1e9
    best_nat = None
    best_rob = None

    for epoch in range(1, args.num_epochs + 1):
        avg_loss = train_one_epoch(
            net, train_loader, optimizer,
            adv_train=args.adv_train,
            attack=args.attack,
            eps=args.eps, alpha=args.alpha, pgd_steps=args.pgd_steps,
            adv_ratio=args.adv_ratio,
            random_start=args.random_start,
        )

        acc_nat = test_natural(net, valid_loader)
        acc_rob = None
        if args.eval_robust:
            acc_rob = test_robust(net, valid_loader, args.attack, args.eps, args.alpha, args.pgd_steps, args.random_start)

        # Metric selection
        score = acc_nat if best_criterion == "natural" else (acc_rob if acc_rob is not None else -1e9)

        # Logging
        if acc_rob is None:
            print(f"[epoch {epoch:03d}] loss={avg_loss:.4f} | nat_acc={acc_nat:.2f}")
        else:
            print(f"[epoch {epoch:03d}] loss={avg_loss:.4f} | nat_acc={acc_nat:.2f} | rob_acc({args.attack})={acc_rob:.2f}")

        # Save best
        if args.save_best and score > best_score:
            best_score = score
            best_nat = acc_nat
            best_rob = acc_rob
            net.save(args.model_file)
            print(f"  -> New BEST ({best_criterion}): score={best_score:.2f}. Saved to {args.model_file}")

    print("Training done.")
    print(f"Best checkpoint metric ({best_criterion}): {best_score:.2f}")
    if best_nat is not None:
        print(f"Best nat_acc: {best_nat:.2f}")
    if best_rob is not None:
        print(f"Best rob_acc({args.attack}): {best_rob:.2f}")

    if args.model_file != Net.model_file:
        print(f"IMPORTANT: the platform loads '{Net.model_file}'. If your best model is '{args.model_file}', "
              f"rename/link it to '{Net.model_file}'.")


if __name__ == "__main__":
    main()
