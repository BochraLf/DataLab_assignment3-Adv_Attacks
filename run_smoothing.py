#!/usr/bin/env python3
"""Small runner to evaluate randomized smoothing (prediction + certification)

Usage examples (PowerShell):
    python run_smoothing.py --model-file models/default_model.pth --n0 100 --n 1000 --sigma 0.25 --subset 200 --certify

This script evaluates a subset (default: 200) of the CIFAR-10 validation set because
full evaluation with large n is very slow. Use GPU if available.
"""
import argparse
import torch
import torchvision
import torchvision.transforms as transforms
# Time
import time

from model import Net
from smoothing import Smooth
from test_smooth import get_validation_loader

# device
use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")

def certified_accuracy_table():
    """
    Compute certified accuracy for a list of radius thresholds.
    Returns: dict radius -> certified accuracy
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-file", default=Net.model_file, help="Path to model weights")
    #parser.add_argument("--model-file", default="models/trained_cifar10_model_NES_Attack.pth", help="Path to model weights")
    parser.add_argument("--n0", type=int, default=100, help="Samples for class selection")
    parser.add_argument("--n", type=int, default=1000, help="Samples for estimation") # more accurate but slower with n>10000
    parser.add_argument("--sigma", type=float, default=0.25, help="Gaussian noise sigma")
    parser.add_argument("--alpha", type=float, default=0.001, help="Significance level")
    parser.add_argument("--subset", type=int, default=200, help="Number of validation samples to evaluate")
    parser.add_argument("--certify", action="store_true", help="Run certification (slower)")
    parser.add_argument("--batch-size", type=int, default=64, help="Validation batch size")
    args = parser.parse_args()

    print("Device:", device)

    # Load model
    net = Net().to(device)
    print(f"Loading weights from {args.model_file}...")
    
    net.load(args.model_file, map_location=device)
    net.eval()

    # Data
    transform = transforms.Compose([transforms.ToTensor()])
    cifar = torchvision.datasets.CIFAR10("./data/", download=True, transform=transform)
    valid_loader = get_validation_loader(cifar, valid_size=10, batch_size=args.batch_size)

    # Quick natural accuracy
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in valid_loader:
            x, y = x.to(device), y.to(device)
            out = net(x)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    print(f"Natural accuracy on validation (no smoothing): {100.0*correct/total:.2f}%")

    # Smoothing wrapper
    smoother = Smooth(sigma=args.sigma, alpha=args.alpha, device=device)

    #radii = [0.0, 0.25, 0.5, 0.75, 1.0]
    radii = torch.linspace(0.0, 1.5, 100)
    # Keep counters for each radius threshold
    stats = {r.item(): {"correct": 0, "total": 0} for r in radii}

    seen = 0
    for x, y in valid_loader:
        x, y = x.to(smoother.device), y.to(smoother.device)

        print(f"Processing batch with {x.size(0)} samples")

        # iterate samples in the batch (certify expects a single sample tensor)
        for i in range(x.size(0)):
            xi = x[i:i+1]
            yi = int(y[i].item())

            # run certification on single example
            result = smoother.certify(net, xi, n0=args.n0, n=args.n)

            if result == "ABSTAIN":
                seen += 1
                if seen >= args.subset:
                    break
                continue

            pred_class, certified_radius = result

            # evaluate for each radius threshold
            for r in radii:
                stats[r.item()]["total"] += 1
                if (pred_class == yi) and (certified_radius >= r.item()):
                    stats[r.item()]["correct"] += 1

            print(f"Sample {seen+1}: true class={yi}, pred class={pred_class}, certified radius={certified_radius:.4f}")

            seen += 1
            if seen >= args.subset:
                break
        if seen >= args.subset:
            break

    # Convert to accuracy
    acc = {r.item(): stats[r.item()]["correct"] / max(stats[r.item()]["total"], 1) for r in radii}
    return acc

if __name__ == "__main__":
    
    acc = certified_accuracy_table()

    print("Certified accuracy table:")
    for r in sorted(acc.keys()):
        print(f"Radius >= {r:.2f}: Certified Accuracy = {100.0*acc[r]:.2f}%")