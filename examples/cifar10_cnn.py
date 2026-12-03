"""End-to-end example: train a small CNN on CIFAR-10 (colour photos, 10 classes) and export it
with 50 test photos and the class names, so the phone's results page shows "cat", "ship", ...

    pip install keypadml torchvision
    python examples/cifar10_cnn.py            # a few minutes on a GPU, longer on a CPU

The network is kept small for old phones: about 34,000 weights and 2.8 million multiply-adds per
photo, roughly 2 s per photo on a Nokia 6600i (which runs convolutions at about 1.3 MMAC/s).
Then copy examples/bench_cifar10/CIFAR10.jar to the phone, run it, copy the results file back, and:

    keypadml report kp_CIFAR10_<n>.json --ref examples/bench_cifar10
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

import keypadml

HERE = Path(__file__).resolve().parent
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
NOKIA_MMACS = 1.3        # measured: Nokia 6600i convolution speed, million multiply-adds per second


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(),
                         nn.MaxPool2d(2))


class SmallCifarNet(nn.Module):
    """3x32x32 -> 16x16x16 -> 32x8x8 -> 64x4x4 -> 10 classes."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64))
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(64 * 4 * 4, 10)

    def forward(self, x):
        return self.fc(self.dropout(torch.flatten(self.features(x), 1)))


def evaluate(model, loader, device):
    model.eval()
    right = total = 0
    with torch.no_grad():
        for x, y in loader:
            right += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
            total += len(y)
    return right / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"), help="folder for (or with) cifar-10-batches-py")
    ap.add_argument("--out", default=str(HERE / "bench_cifar10"))
    ap.add_argument("--n", type=int, default=50, help="test photos embedded in the jar")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--int8", action="store_true", help="int8 weights (smaller jar)")
    a = ap.parse_args()

    norm = transforms.Normalize(MEAN, STD)
    train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                                   transforms.ToTensor(), norm])
    test_tf = transforms.Compose([transforms.ToTensor(), norm])
    train = datasets.CIFAR10(a.data, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10(a.data, train=False, download=True, transform=test_tf)

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmallCifarNet().to(device)
    loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=4)
    test_loader = torch.utils.data.DataLoader(test, batch_size=512, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.epochs * len(loader))
    for epoch in range(a.epochs):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(x.to(device)), y.to(device)).backward()
            opt.step()
            sched.step()
        print(f"epoch {epoch + 1}/{a.epochs}: test accuracy {evaluate(model, test_loader, device):.1%}")

    inputs, labels = keypadml.sample(test, n=a.n)
    result = keypadml.export(model, inputs, labels, out_dir=a.out, name="CIFAR10", runs=3, warmup=1,
                             profile_reps=2, weights="int8" if a.int8 else "float32",
                             class_names=test.classes, photo=dict(mean=MEAN, std=STD))  # Try it
    print(result)
    macs = result.info["macs"]
    timed = a.n * 3 + 1 + 2
    print(f"On a Nokia 6600i (~{NOKIA_MMACS} MMAC/s): about {macs / NOKIA_MMACS / 1e6:.1f} s per photo, "
          f"{timed * macs / NOKIA_MMACS / 1e6 / 60:.0f} minutes for the whole benchmark.")
    try:
        print(keypadml.verify(result))
    except keypadml.JavaNotFoundError:
        print("(install Java 8+ to check the jar on this computer with `keypadml verify`)")


if __name__ == "__main__":
    main()
