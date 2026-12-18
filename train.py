"""Train the CNN.   python train.py --dataset mnist --epochs 8
                   python train.py --dataset emnist --epochs 12
Saves the best checkpoint to model.pt"""
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from model import CNN, LABELS

# (mean, std) of each dataset's pixels, used to normalize inputs
STATS = {"mnist": (0.1307, 0.3081), "emnist": (0.1751, 0.3332)}


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_loaders(name, batch_size):
    mean, std = STATS[name]
    fix = []
    if name == "emnist":
        # EMNIST images are stored rotated/flipped; swap H and W to fix.
        fix = [transforms.Lambda(lambda t: t.transpose(1, 2))]
    base = [transforms.ToTensor()] + fix
    # Augmentation makes the model robust to hand-drawn variety.
    train_tf = transforms.Compose(
        base
        + [
            transforms.RandomAffine(degrees=12, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.Normalize(mean, std),
        ]
    )
    test_tf = transforms.Compose(base + [transforms.Normalize(mean, std)])

    if name == "mnist":
        train = datasets.MNIST("data", train=True, download=True, transform=train_tf)
        test = datasets.MNIST("data", train=False, download=True, transform=test_tf)
    else:
        train = datasets.EMNIST("data", split="balanced", train=True, download=True, transform=train_tf)
        test = datasets.EMNIST("data", split="balanced", train=False, download=True, transform=test_tf)

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=2),
        DataLoader(test, batch_size=512, num_workers=2),
    )


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    return correct / total


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["mnist", "emnist"], default="mnist")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--out", default="model.pt")
    args = p.parse_args()

    device = get_device()
    print(f"Device: {device}")
    train_loader, test_loader = get_loaders(args.dataset, args.batch_size)

    num_classes = len(LABELS[args.dataset])
    model = CNN(num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=4, gamma=0.5)

    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            running += loss.item() * x.size(0)
        sched.step()
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}/{args.epochs}  loss {running / len(train_loader.dataset):.4f}  test acc {acc:.4f}")
        if acc > best:
            best = acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "dataset": args.dataset,
                    "num_classes": num_classes,
                    "mean": STATS[args.dataset][0],
                    "std": STATS[args.dataset][1],
                },
                args.out,
            )
            print(f"  saved {args.out}")
    print(f"Best test accuracy: {best:.4f}")


if __name__ == "__main__":
    main()
