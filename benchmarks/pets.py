"""Trains one network of docs/benchmark-plan.md on Pets (cat or dog) and exports its jar.

    python benchmarks/pets.py 06_pets_s4_304
    python benchmarks/pets.py 14_pets_s4_320
    python benchmarks/pets.py 06_pets_s4_304 --export-only   # the jar again from the saved weights

The network is trained on the trainval split for a fixed number of epochs; the last epoch is kept and the
test split is only used once, at the end. Cats are about a third of the photos, so the balanced accuracy
is reported too. The jar holds real test photos: with one photo, the same one for every jar, taken by a
fixed seed from the test photos whose short side is at least MIN_SIDE (so no jar enlarges it).

Training takes random crops of `size` from photos resized to size * 9/8 (one crop offset and one flip per
batch); testing and the jar use the photo resized to `size` and centre-cropped. Two experiments:

* Image size (01-06, and 14 for the memory limit): one network, the stride-4 net, from 96 to 320 pixels.
  It sees 40 x 40 pixels per feature, so on bigger photos it sees a smaller part of the animal and the
  accuracy falls as the size grows: these jars measure time and memory against size.
* Architecture (08, 22-25): five networks at the same size, 88 x 88, the largest at which all of them
  fit a 2 MB Java heap (ResNet-8 needs about 1.8 MB there).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import BENCH, ROOT, export_and_record, guard, load_weights  # noqa: E402

DATA = ROOT / "examples" / "data"
MIN_SIDE = 328
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLASSES = ["cat", "dog"]
RECIPE = dict(seed=0, optimizer="AdamW", lr=3e-3, weight_decay=5e-4, schedule="OneCycleLR", batch=64,
              train_split="trainval", test_split="test",
              train_transform="Resize(size * 9 // 8) (short side), CenterCrop, then a random crop of size "
                              "(one offset per batch) and a horizontal flip (p=0.5, per batch)",
              test_transform="Resize(size) (short side), CenterCrop(size)", normalise_mean=MEAN, normalise_std=STD,
              jar_photos=f"test photos with a short side >= {MIN_SIDE}, in a fixed random order (seed 0)")


def cb(i, o, k=3, s=1, p=1, g=1):
    return [nn.Conv2d(i, o, k, stride=s, padding=p, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU()]


def stride_net(stride):
    return nn.Sequential(*cb(3, 16, stride, stride, 0), *cb(16, 32), nn.MaxPool2d(2), *cb(32, 64), nn.MaxPool2d(2),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2))


def stride8_net():
    return nn.Sequential(*cb(3, 16, 8, 8, 0), *cb(16, 32), nn.MaxPool2d(2), *cb(32, 64),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 2))


def cnn3():
    """Three conv blocks, as in examples/cifar10_cnn.py, with adaptive pooling for any input size."""
    return nn.Sequential(*cb(3, 16), nn.MaxPool2d(2), *cb(16, 32), nn.MaxPool2d(2), *cb(32, 64), nn.MaxPool2d(2),
                         nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(64 * 16, 2))


class ResNet8(nn.Module):
    """ResNet-8 as in MLPerf Tiny (16-32-64 channels, three residual blocks), 2 classes."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(*cb(3, 16))
        self.blocks, self.short = nn.ModuleList(), nn.ModuleList()
        i = 16
        for o, s in ((16, 1), (32, 2), (64, 2)):
            self.blocks.append(nn.Sequential(*cb(i, o, 3, s, 1), nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o)))
            self.short.append(nn.Identity() if s == 1 and i == o else nn.Conv2d(i, o, 1, s))
            i = o
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.stem(x)
        for b, s in zip(self.blocks, self.short):
            x = F.relu(b(x) + s(x))
        return self.fc(x.mean((2, 3)))


def mobilenet_v1():
    """MobileNetV1 with width 0.25 (as in MLPerf Tiny visual wake words), 2 classes."""
    ch = [8, 16, 32, 32, 64, 64, 128, 128, 128, 128, 128, 128, 256, 256]
    st = [1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 2, 1]
    layers = cb(3, 8, 3, 2, 1)
    for i in range(13):
        layers += cb(ch[i], ch[i], 3, st[i], 1, ch[i]) + cb(ch[i], ch[i + 1], 1, 1, 0)
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, 2))


# name: (network, input size, photos in the jar)
JARS = {f"{n:02d}_pets_s4_{s}": (lambda: stride_net(4), s, 1)
        for n, s in ((1, 96), (2, 128), (3, 192), (4, 256), (5, 288), (6, 304), (14, 320))}
JARS.update({
    "08_pets_res8_88": (ResNet8, 88, 1),
    "22_pets_s4_88": (lambda: stride_net(4), 88, 1),
    "23_pets_cnn3_88": (cnn3, 88, 1),
    "24_pets_mbv1_88": (mobilenet_v1, 88, 1),
    "25_pets_s8_88": (stride8_net, 88, 1),
})
assert all(size <= MIN_SIDE for _, size, _ in JARS.values()), "a jar bigger than MIN_SIDE would enlarge its photos"


def load(split, side):
    """All photos of a split: short side resized to `side`, centre crop, uint8 (N, 3, side, side)."""
    ds = OxfordIIITPet(DATA, split=split, target_types="binary-category", download=True)
    tf = transforms.Compose([transforms.Resize(side), transforms.CenterCrop(side), transforms.PILToTensor()])
    xs = torch.empty(len(ds), 3, side, side, dtype=torch.uint8)
    ys = torch.empty(len(ds), dtype=torch.long)

    def one(i):
        im, y = ds[i]
        return i, tf(im.convert("RGB")), y
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(12) as ex:
        for i, t, y in ex.map(one, range(len(ds))):
            xs[i], ys[i] = t, y
    return xs, ys


def normalise(x, device):
    m = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x.to(device).float() / 255 - m) / s


def test_photos(size, count):
    """`count` fixed test photos (seed 0) with a short side of at least MIN_SIDE, resized like the test split."""
    ds = OxfordIIITPet(DATA, split="test", target_types="binary-category", download=True)
    tf = transforms.Compose([transforms.Resize(size), transforms.CenterCrop(size), transforms.PILToTensor()])
    xs, ys, idx = [], [], []
    for i in torch.randperm(len(ds), generator=torch.Generator().manual_seed(0)).tolist():
        im, y = ds[i]
        if min(im.size) >= MIN_SIDE:
            xs.append(tf(im.convert("RGB")))
            ys.append(y)
            idx.append(i)
            if len(xs) == count:
                break
    return normalise(torch.stack(xs), "cpu"), torch.tensor(ys), idx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jar", choices=sorted(JARS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--export-only", action="store_true", help="the jar again from bench/<jar>/weights.pt")
    ap.add_argument("--force", action="store_true", help="train again although weights exist")
    a = ap.parse_args()
    make, size, count = JARS[a.jar]
    out = BENCH / a.jar
    if a.export_only:
        epochs = json.loads((out / "train.json").read_text())["epochs"]
        finish(load_weights(make(), out), a.jar, size, count, out, epochs)
        return
    guard(out, a.force)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(RECIPE["seed"])

    t0 = time.time()
    big = size + size // 8
    xtr, ytr = load(RECIPE["train_split"], big)
    print(f"{a.jar}: {len(xtr)} training photos ({time.time() - t0:.0f} s to load)", flush=True)

    model = make().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["lr"], weight_decay=RECIPE["weight_decay"])
    batch = RECIPE["batch"]
    steps = a.epochs * (len(xtr) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=RECIPE["lr"], total_steps=steps)
    for epoch in range(a.epochs):
        model.train()
        order = torch.randperm(len(xtr))
        total = 0.0
        for b in range(len(xtr) // batch):
            i = order[b * batch:(b + 1) * batch]
            dy, dx = torch.randint(0, big - size + 1, (2,)).tolist()
            x = normalise(xtr[i][:, :, dy:dy + size, dx:dx + size], device)
            if torch.rand(()) < 0.5:
                x = x.flip(3)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), ytr[i].to(device))
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        if (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1}/{a.epochs}: training loss {total / (len(xtr) // batch):.3f}", flush=True)

    model = model.cpu().eval()
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "weights.pt")
    finish(model, a.jar, size, count, out, a.epochs)


def finish(model, name, size, count, out, epochs):
    """Accuracy on the whole test split, then the jar with the fixed test photos, and train.json."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    xte, yte = load(RECIPE["test_split"], size)
    model = model.to(device).eval()
    with torch.no_grad():
        pred = torch.cat([model(normalise(xte[k:k + 64], device)).argmax(1).cpu() for k in range(0, len(xte), 64)])
    acc = (pred == yte).float().mean().item()
    per_class = [(pred[yte == c] == c).float().mean().item() for c in (0, 1)]
    print(f"test: accuracy {acc:.2%}, balanced {sum(per_class) / 2:.2%} (cat {per_class[0]:.2%}, dog {per_class[1]:.2%}); "
          f"always answering dog: {(yte == 1).float().mean():.2%}")
    x, y, idx = test_photos(size, count)
    export_and_record(model, x, y, out, name, CLASSES, dict(
        dataset="Oxford-IIIT Pet (cat/dog), torchvision OxfordIIITPet binary-category (0 = cat, 1 = dog)",
        size=size, epochs=epochs, recipe=RECIPE, test_photos=len(yte), test_accuracy=acc,
        balanced_accuracy=sum(per_class) / 2, cat_accuracy=per_class[0], dog_accuracy=per_class[1],
        dog_share=(yte == 1).float().mean().item(), test_photo_indices=idx, test_photo_labels=y.tolist()),
        photo=dict(mean=list(MEAN), std=list(STD)))


if __name__ == "__main__":
    main()
