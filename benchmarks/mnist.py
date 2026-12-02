"""Jar 11 of docs/benchmark-plan.md: LeNet on MNIST, 20 test digits.

    python benchmarks/mnist.py
    python benchmarks/mnist.py --export-only      # the jar again from the saved weights

Same network as examples/mnist_lenet.py, trained for a fixed number of epochs on the training set; the test
set is used once, at the end. The 20 digits in the jar are a fixed random sample (seed 0) of the test set.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BENCH, ROOT, export_and_record, guard, load_weights  # noqa: E402

sys.path.insert(0, str(ROOT / "examples"))
from mnist_lenet import LeNet  # noqa: E402

NAME = "11_mnist_lenet_28"
N = 20
RECIPE = dict(seed=0, optimizer="Adam", lr=2e-3, batch=128, normalise_mean=0.1307, normalise_std=0.3081,
              jar_digits="test digits torch.randperm(10000, seed 0)[:20], as retrobench.sample(test, n=20)")


def datasets_():
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((RECIPE["normalise_mean"],),
                                                                         (RECIPE["normalise_std"],))])
    data = ROOT / "examples" / "data"
    return (datasets.MNIST(data, train=True, download=True, transform=tf),
            datasets.MNIST(data, train=False, download=True, transform=tf))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--export-only", action="store_true", help="the jar again from bench/<jar>/weights.pt")
    ap.add_argument("--force", action="store_true", help="train again although weights exist")
    a = ap.parse_args()
    out = BENCH / NAME
    train, test = datasets_()
    if a.export_only:
        finish(load_weights(LeNet(), out), test, out, json.loads((out / "train.json").read_text())["epochs"])
        return
    guard(out, a.force)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(RECIPE["seed"])
    model = LeNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=RECIPE["lr"])
    loader = torch.utils.data.DataLoader(train, batch_size=RECIPE["batch"], shuffle=True)
    for epoch in range(a.epochs):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(x.to(device)), y.to(device)).backward()
            opt.step()
        print(f"epoch {epoch + 1}/{a.epochs}", flush=True)
    model = model.cpu().eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "weights.pt")
    finish(model, test, out, a.epochs)


def finish(model, test, out, epochs):
    """Accuracy on the whole test set, then the jar with the fixed 20 digits, and train.json."""
    right = 0
    with torch.no_grad():
        for x, y in torch.utils.data.DataLoader(test, batch_size=1000):
            right += (model(x).argmax(1) == y).sum().item()
    acc = right / len(test)
    print(f"test accuracy {acc:.2%} on {len(test)} digits")
    idx = torch.randperm(len(test), generator=torch.Generator().manual_seed(0))[:N].tolist()
    x = torch.stack([test[i][0] for i in idx])
    y = torch.tensor([test[i][1] for i in idx])
    export_and_record(model, x, y, out, NAME, [str(i) for i in range(10)], dict(
        dataset="MNIST (torchvision)", epochs=epochs, recipe=RECIPE, test_digits=len(test), test_accuracy=acc,
        test_digit_indices=idx, test_digit_labels=y.tolist()))


if __name__ == "__main__":
    main()
