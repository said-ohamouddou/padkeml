"""End-to-end example: train a small LeNet on MNIST, export it with 100 test digits.

    pip install keypadml torchvision
    python examples/mnist_lenet.py            # ~1-2 minutes on a laptop CPU

Then copy examples/bench_lenet/LeNet.jar to the phone, run it, copy the results file back, and:

    keypadml report kp_LeNet_<n>.json --ref examples/bench_lenet
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

import keypadml

HERE = Path(__file__).resolve().parent


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, padding=2)
        self.bn1 = nn.BatchNorm2d(6)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.bn2 = nn.BatchNorm2d(16)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.bn1(self.conv1(x))), 2)
        x = F.max_pool2d(F.relu(self.bn2(self.conv2(x))), 2)
        x = torch.flatten(x, 1)
        return self.fc3(F.relu(self.fc2(F.relu(self.fc1(x)))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "data"))
    ap.add_argument("--out", default=str(HERE / "bench_lenet"))
    ap.add_argument("--n", type=int, default=100, help="test digits embedded in the jar")
    ap.add_argument("--int8", action="store_true", help="int8 weights (smaller jar)")
    a = ap.parse_args()

    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    train = datasets.MNIST(a.data, train=True, download=True, transform=tf)
    test = datasets.MNIST(a.data, train=False, download=True, transform=tf)

    torch.manual_seed(0)
    model = LeNet()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loader = torch.utils.data.DataLoader(train, batch_size=128, shuffle=True)
    model.train()
    for i, (x, y) in enumerate(loader):
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
        if i % 100 == 0:
            print(f"step {i}/{len(loader)}")

    inputs, labels = keypadml.sample(test, n=a.n)
    result = keypadml.export(model, inputs, labels, out_dir=a.out, name="LeNet", runs=5, warmup=2,
                             weights="int8" if a.int8 else "float32", class_names=[str(d) for d in range(10)],
                             photo=dict(mean=[0.1307], std=[0.3081], digits=True))  # Try it: photos of digits
    print(result)
    try:
        print(keypadml.verify(result))
    except keypadml.JavaNotFoundError:
        print("(install Java 8+ to check the jar on this computer with `keypadml verify`)")


if __name__ == "__main__":
    main()
