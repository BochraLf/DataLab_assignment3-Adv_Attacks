#!/usr/bin/env python3
import os, sys
import argparse
import importlib.util

import torch
import torchvision
import torchvision.transforms as transforms

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")


def load_project(project_dir):
    module_filename = os.path.join(project_dir, "model.py")
    if not (os.path.isdir(project_dir) and os.path.isfile(module_filename)):
        raise FileNotFoundError(f"Fatal: '{project_dir}' is not a valid project directory (missing model.py).")

    print(f"Found valid project in '{project_dir}'.")
    sys.path = [project_dir] + sys.path

    spec = importlib.util.spec_from_file_location("model", module_filename)
    project_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(project_module)
    return project_module


@torch.no_grad()
def test_natural(net, loader, num_samples=1):
    """
    If num_samples>1 (randomized networks), we average log-probabilities across samples.
    """
    net.eval()
    correct, total = 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        # average log-probs over num_samples forward passes
        logp_sum = None
        for _ in range(num_samples):
            out = net(images)  # log-probs
            logp_sum = out if logp_sum is None else (logp_sum + out)

        avg_logp = logp_sum / float(num_samples)
        pred = avg_logp.argmax(dim=1)

        total += labels.size(0)
        correct += (pred == labels).sum().item()

    return 100.0 * correct / max(total, 1)


def get_validation_loader(dataset, valid_size=1024, batch_size=256, num_workers=2):
    indices = list(range(len(dataset)))
    valid_sampler = torch.utils.data.SubsetRandomSampler(indices[:valid_size])
    return torch.utils.data.DataLoader(
        dataset, sampler=valid_sampler, batch_size=batch_size,
        num_workers=num_workers, pin_memory=use_cuda
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("project_dir", metavar="project-dir", nargs="?", default=os.getcwd(),
                        help="Path to the project directory to test.")
    parser.add_argument("-b", "--batch-size", type=int, default=256)
    parser.add_argument("-s", "--num-samples", type=int, default=1,
                        help="Num samples for testing (useful for randomized networks).")
    parser.add_argument("--valid-size", type=int, default=1024)

    args = parser.parse_args()

    project_module = load_project(args.project_dir)

    net = project_module.Net().to(device)
    net.load_for_testing(project_dir=args.project_dir)

    transform = transforms.Compose([transforms.ToTensor()])
    cifar = torchvision.datasets.CIFAR10("./data/", download=True, transform=transform)
    valid_loader = get_validation_loader(cifar, valid_size=args.valid_size, batch_size=args.batch_size)

    acc_nat = test_natural(net, valid_loader, num_samples=args.num_samples)
    print(f"Model nat accuracy (valid subset): {acc_nat:.2f}")


if __name__ == "__main__":
    main()
