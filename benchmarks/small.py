"""Jars 15-21 of docs/benchmark-plan.md: seven small datasets and models, 20 test inputs each.

    python benchmarks/small.py 15_cifar_res8_32
    python benchmarks/small.py 15_cifar_res8_32 --export-only     # the jar again from the saved weights

Each network is trained on the training split for a fixed number of epochs (last epoch kept); the test split
is used once, at the end. Inputs are normalised with the training split's per-channel mean and std. The 20
inputs in each jar are test inputs torch.randperm(n, seed 0)[:20].
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BENCH, ROOT, export_and_record, guard, load_weights  # noqa: E402

sys.path.insert(0, str(ROOT / "examples"))
from mnist_lenet import LeNet  # noqa: E402

DATA = ROOT / "examples" / "data"
N = 20
HAR = DATA / "uci_har" / "UCI HAR Dataset"
HAR_SIGNALS = ["body_acc_x", "body_acc_y", "body_acc_z", "body_gyro_x", "body_gyro_y", "body_gyro_z",
               "total_acc_x", "total_acc_y", "total_acc_z"]


def cb(i, o, k=3, s=1, p=1):
    return [nn.Conv2d(i, o, k, stride=s, padding=p, bias=False), nn.BatchNorm2d(o), nn.ReLU()]


class ResNet8(nn.Module):
    """ResNet-8 as in MLPerf Tiny image classification (16-32-64 channels)."""

    def __init__(self, classes):
        super().__init__()
        self.stem = nn.Sequential(*cb(3, 16))
        self.blocks, self.short = nn.ModuleList(), nn.ModuleList()
        i = 16
        for o, s in ((16, 1), (32, 2), (64, 2)):
            self.blocks.append(nn.Sequential(*cb(i, o, 3, s, 1), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)))
            self.short.append(nn.Identity() if s == 1 and i == o else nn.Conv2d(i, o, 1, s))
            i = o
        self.fc = nn.Linear(64, classes)

    def forward(self, x):
        x = self.stem(x)
        for b, s in zip(self.blocks, self.short):
            x = F.relu(b(x) + s(x))
        return self.fc(x.mean((2, 3)))


def cnn3(classes):
    """Three conv blocks, as in examples/cifar10_cnn.py."""
    return nn.Sequential(*cb(3, 16), nn.MaxPool2d(2), *cb(16, 32), nn.MaxPool2d(2), *cb(32, 64), nn.MaxPool2d(2),
                         nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(64 * 16, classes))


def har_cnn(classes):
    """A 1-D CNN over time for 9 sensor signals (input 9 x 1 x 128, convolutions along time only)."""
    return nn.Sequential(*cb(9, 32, (1, 5), 1, (0, 2)), nn.MaxPool2d((1, 2)), *cb(32, 64, (1, 5), 1, (0, 2)),
                         nn.MaxPool2d((1, 2)), *cb(64, 64, (1, 3), 1, (0, 1)), nn.Dropout(0.3),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, classes))


def mlp(classes):
    """Fully connected only: 784-256-128-10."""
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                         nn.Linear(128, classes))


def torchvision_split(name, train):
    """uint8 images (N, C, H, W) and labels of a torchvision dataset."""
    if name == "cifar10":
        d = datasets.CIFAR10(DATA, train=train, download=True)
        return torch.tensor(d.data).permute(0, 3, 1, 2), torch.tensor(d.targets), d.classes
    if name == "cifar100":
        d = datasets.CIFAR100(DATA, train=train, download=True)
        return torch.tensor(d.data).permute(0, 3, 1, 2), torch.tensor(d.targets), d.classes
    if name in ("fmnist", "mnist"):
        d = (datasets.FashionMNIST if name == "fmnist" else datasets.MNIST)(DATA, train=train, download=True)
        return d.data.unsqueeze(1), d.targets.clone(), [str(c) for c in d.classes]
    if name == "svhn":
        d = datasets.SVHN(DATA / "svhn", split="train" if train else "test", download=True)
        return torch.tensor(d.data), torch.tensor(d.labels), [str(i) for i in range(10)]
    if name == "gtsrb":
        d = datasets.GTSRB(DATA, split="train" if train else "test", download=True)
        xs, ys = [], []
        for path, y in d._samples:
            from PIL import Image
            with Image.open(path) as im:
                xs.append(torch.tensor(np.asarray(im.convert("RGB").resize((32, 32), Image.BILINEAR))).permute(2, 0, 1))
            ys.append(y)
        return torch.stack(xs), torch.tensor(ys), [str(i) for i in range(43)]
    raise ValueError(name)


def har_split(train):
    """UCI-HAR raw inertial signals: (N, 9, 1, 128) float and labels 0-5."""
    part = "train" if train else "test"
    x = np.stack([np.loadtxt(HAR / part / "Inertial Signals" / f"{s}_{part}.txt", dtype=np.float32)
                  for s in HAR_SIGNALS], 1)
    y = np.loadtxt(HAR / part / f"y_{part}.txt", dtype=np.int64) - 1
    names = [line.split()[1].lower() for line in (HAR / "activity_labels.txt").read_text().splitlines()]
    return torch.tensor(x).unsqueeze(2), torch.tensor(y), names


# name: (dataset, model maker, epochs, augmentation)
JARS = {
    "15_cifar_res8_32": ("cifar10", lambda c: ResNet8(c), 40, "crop+flip"),
    "16_c100_res8_32": ("cifar100", lambda c: ResNet8(c), 40, "crop+flip"),
    "17_fmnist_lenet_28": ("fmnist", lambda c: LeNet(), 15, "none"),
    "18_svhn_cnn3_32": ("svhn", cnn3, 20, "crop"),
    "19_gtsrb_cnn3_32": ("gtsrb", cnn3, 20, "crop"),
    "20_har_cnn1_1x128": ("har", har_cnn, 40, "none"),
    "21_mnist_mlp_28": ("mnist", mlp, 15, "none"),
}
# Colour photos of objects, signs and house numbers: the phone's "Try it" can classify a snapshot of one.
# Not for digits / clothing on black (MNIST, Fashion-MNIST) or sensor signals (HAR).
PHOTO_DATASETS = ("cifar10", "cifar100", "svhn", "gtsrb")
RECIPE = dict(seed=0, optimizer="AdamW", lr=3e-3, weight_decay=5e-4, schedule="OneCycleLR", batch=128,
              crop="pad 4 then a random 32x32 crop (one offset per batch)", flip="horizontal, per input, p=0.5",
              normalise="per-channel mean and std of the training split",
              jar_inputs="test inputs torch.randperm(n, seed 0)[:20]")


def data(name):
    if name == "har":
        (xtr, ytr, classes), (xte, yte, _) = har_split(True), har_split(False)
        mean = xtr.mean((0, 2, 3), keepdim=True)
        std = xtr.std((0, 2, 3), keepdim=True)
    else:
        (xtr, ytr, classes), (xte, yte, _) = torchvision_split(name, True), torchvision_split(name, False)
        xtr, xte = xtr.float() / 255, xte.float() / 255
        mean = xtr.mean((0, 2, 3), keepdim=True)
        std = xtr.std((0, 2, 3), keepdim=True)
    return (xtr - mean) / std, ytr, (xte - mean) / std, yte, classes, mean.flatten().tolist(), std.flatten().tolist()


def augment(x, kind):
    if "crop" in kind:
        dy, dx = torch.randint(0, 9, (2,)).tolist()
        x = F.pad(x, (4, 4, 4, 4))[:, :, dy:dy + 32, dx:dx + 32]
    if "flip" in kind:
        x = torch.where(torch.rand(len(x), 1, 1, 1, device=x.device) < 0.5, x.flip(3), x)
    return x


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jar", choices=sorted(JARS))
    ap.add_argument("--export-only", action="store_true", help="the jar again from bench/<jar>/weights.pt")
    ap.add_argument("--force", action="store_true", help="train again although weights exist")
    a = ap.parse_args()
    name, make, epochs, aug = JARS[a.jar]
    out = BENCH / a.jar
    xtr, ytr, xte, yte, classes, mean, std = data(name)
    if a.export_only:
        finish(load_weights(make(len(classes)), out), a.jar, name, classes, xte, yte, mean, std, epochs, aug, len(xtr), out)
        return
    guard(out, a.force)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(RECIPE["seed"])
    model = make(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    batch = RECIPE["batch"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=RECIPE["lr"], total_steps=epochs * (len(xtr) // batch))
    xtr_d, ytr_d = xtr.to(device), ytr.to(device)
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(xtr), device=device)
        for b in range(len(xtr) // batch):
            i = order[b * batch:(b + 1) * batch]
            opt.zero_grad()
            F.cross_entropy(model(augment(xtr_d[i], aug)), ytr_d[i]).backward()
            opt.step()
            sched.step()
        if (epoch + 1) % 5 == 0:
            print(f"epoch {epoch + 1}/{epochs}", flush=True)
    model = model.cpu().eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "weights.pt")
    finish(model, a.jar, name, classes, xte, yte, mean, std, epochs, aug, len(xtr), out)


def finish(model, jar, name, classes, xte, yte, mean, std, epochs, aug, n_train, out):
    """Accuracy on the whole test split, then the jar with 20 fixed test inputs, and train.json."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    with torch.no_grad():
        pred = torch.cat([model(xte[k:k + 1000].to(device)).argmax(1).cpu() for k in range(0, len(xte), 1000)])
    acc = (pred == yte).float().mean().item()
    print(f"{jar}: test accuracy {acc:.2%} on {len(xte)} inputs ({len(classes)} classes)")
    idx = torch.randperm(len(xte), generator=torch.Generator().manual_seed(0))[:N]
    export_and_record(model, xte[idx], yte[idx], out, jar, classes, dict(
        dataset=name, classes=len(classes), epochs=epochs, augmentation=aug, recipe=RECIPE, training_inputs=n_train,
        test_inputs=len(xte), test_accuracy=acc, normalise_mean=mean, normalise_std=std,
        test_input_indices=idx.tolist(), test_input_labels=yte[idx].tolist()),
        photo=dict(mean=mean, std=std) if name in PHOTO_DATASETS else None)


if __name__ == "__main__":
    main()
