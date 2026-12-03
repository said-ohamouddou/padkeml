"""Example: a big colour image on an old phone, benchmarked as a single input.

    python examples/big_input.py                      # trains (GPU: a few minutes), exports 256x256
    python examples/big_input.py --sizes 256 288      # also a 288x288 jar

With big images the input itself fills the phone's memory: one colour image takes 15 bytes per
pixel on the phone (3 as stored bytes, 12 as floats in the network). So the network shrinks the
image at once with a 4x4, stride-4 first layer ("patchify"), and the jar holds a single image.
Export estimates for this network: 256x256 needs about 1.4 MB of Java heap (a Nokia 6600i has
a 2 MB heap), 288x288 about 1.7 MB. About 41 million multiply-adds at 256x256: 36 s per image
on a Nokia 6600i (measured).

The network is trained on CIFAR-10 photos (32x32) enlarged to the input size, so the phone's
picture looks soft. Then copy examples/bench_big256/Big256.jar to the phone, run it, and:

    keypadml report kp_Big256_<n>.json --ref examples/bench_big256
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


def conv_bn(cin, cout, k, stride=1, padding=0):
    return [nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False), nn.BatchNorm2d(cout), nn.ReLU()]


class BigInputNet(nn.Module):
    """Any input size: a stride-4 first layer, two conv blocks, global average pooling, 10 classes."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            *conv_bn(3, 16, 4, stride=4),
            *conv_bn(16, 32, 3, padding=1), nn.MaxPool2d(2),
            *conv_bn(32, 64, 3, padding=1), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1))
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        return self.fc(torch.flatten(self.features(x), 1))


def enlarge(x, size):
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"), help="folder for (or with) cifar-10-batches-py")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256], help="input sizes to export (one jar each)")
    ap.add_argument("--train-size", type=int, default=256, help="image size used for training")
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()

    norm = transforms.Normalize(MEAN, STD)
    train = datasets.CIFAR10(a.data, train=True, download=True, transform=transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm]))
    test = datasets.CIFAR10(a.data, train=False, download=True, transform=transforms.Compose([
        transforms.ToTensor(), norm]))

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = BigInputNet().to(device)
    loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True, num_workers=4)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=a.epochs * len(loader))
    for epoch in range(a.epochs):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(enlarge(x.to(device), a.train_size)), y.to(device)).backward()
            opt.step()
            sched.step()
        model.eval()
        right = 0
        with torch.no_grad():
            for x, y in torch.utils.data.DataLoader(test, batch_size=256):
                right += (model(enlarge(x.to(device), a.train_size)).argmax(1).cpu() == y).sum().item()
        print(f"epoch {epoch + 1}/{a.epochs}: test accuracy at {a.train_size}x{a.train_size}: {right / len(test):.1%}")

    model = model.cpu().eval()
    photo, label = keypadml.sample(test, n=1, seed=0)
    for size in a.sizes:
        x = enlarge(photo, size)
        with torch.no_grad():
            p = F.softmax(model(x), 1)[0]
        print(f"\n{size}x{size}: the photo is a {test.classes[label[0]]}; PyTorch says {test.classes[p.argmax()]} "
              f"({p.max():.0%})")
        result = keypadml.export(model, x, label, out_dir=HERE / f"bench_big{size}", name=f"Big{size}",
                                 runs=3, warmup=1, profile_reps=1, class_names=test.classes,
                                 photo=dict(mean=MEAN, std=STD))  # Try it
        print(result)
        macs = result.info["macs"]
        print(f"On a Nokia 6600i (~{NOKIA_MMACS} MMAC/s): about {macs / NOKIA_MMACS / 1e6:.0f} s per run, "
              f"{(1 + 3 + 2) * macs / NOKIA_MMACS / 1e6 / 60:.0f} minutes in all (warm-up, 3 timed runs, profiling).")
        try:
            print(keypadml.verify(result))
        except keypadml.JavaNotFoundError:
            print("(install Java 8+ to check the jar on this computer with `keypadml verify`)")


if __name__ == "__main__":
    main()
