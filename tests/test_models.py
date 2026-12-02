"""Every supported operation and option, exported and run with the phone's Java code on the desktop."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import retrobench


def rand_bn(bn):
    with torch.no_grad():
        bn.running_mean.uniform_(-1, 1)
        bn.running_var.uniform_(0.5, 2)
        if bn.weight is not None:
            bn.weight.uniform_(0.5, 1.5)
            bn.bias.uniform_(-0.5, 0.5)
    return bn


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(1, 6, 5, padding=2)
        self.b1 = rand_bn(nn.BatchNorm2d(6))
        self.c2 = nn.Conv2d(6, 16, 5)
        self.f1 = nn.Linear(400, 120)
        self.drop = nn.Dropout(0.5)
        self.f2 = nn.Linear(120, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.b1(self.c1(x))), 2)
        x = torch.max_pool2d(torch.relu(self.c2(x)), 2)
        x = x.view(x.size(0), -1)
        return self.f2(self.drop(F.relu(self.f1(x))))


def test_lenet_with_labels(roundtrip):
    x = torch.rand(12, 1, 28, 28)
    y = torch.randint(0, 10, (12,))
    res, rep = roundtrip(LeNet(), x, y)
    assert len(res.info["ops"]) == 6               # BN folded, ReLUs fused
    assert rep.accuracy() == pytest.approx(res.info["torch_accuracy"])
    assert len(rep.layers) == 6


@pytest.mark.parametrize("conv", [
    dict(in_channels=3, out_channels=8, kernel_size=3),
    dict(in_channels=3, out_channels=8, kernel_size=3, stride=2, padding=1),
    dict(in_channels=3, out_channels=8, kernel_size=(3, 5), stride=(2, 1), padding=(1, 2)),
    dict(in_channels=3, out_channels=6, kernel_size=3, dilation=2, padding=2),
    dict(in_channels=4, out_channels=8, kernel_size=3, groups=2, padding=1, bias=False),
    dict(in_channels=8, out_channels=8, kernel_size=3, groups=8, padding=1),          # depthwise
    dict(in_channels=8, out_channels=16, kernel_size=1),                              # pointwise
    dict(in_channels=3, out_channels=4, kernel_size=5, padding="same"),
    dict(in_channels=3, out_channels=4, kernel_size=3, padding="valid", stride=3),
    dict(in_channels=3, out_channels=4, kernel_size=7, stride=2, padding=3),
])
def test_conv_options(roundtrip, conv):
    m = nn.Sequential(nn.Conv2d(**conv), nn.Flatten(), nn.LazyLinear(5))
    x = torch.randn(3, conv["in_channels"], 13, 11)
    m(x)                                                   # materialise LazyLinear
    roundtrip(m, x, input_dtype="float32")


@pytest.mark.parametrize("pool", [
    nn.MaxPool2d(2),
    nn.MaxPool2d(3, stride=2, ceil_mode=True),
    nn.MaxPool2d(3, stride=2, padding=1, dilation=2),
    nn.AvgPool2d(2),
    nn.AvgPool2d(3, stride=2, padding=1),
    nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False),
    nn.AvgPool2d(3, stride=2, padding=1, ceil_mode=True),
    nn.AvgPool2d(3, stride=2, ceil_mode=True, count_include_pad=False),
    nn.AvgPool2d(2, divisor_override=3),
    nn.AdaptiveAvgPool2d((3, 2)),
    nn.AdaptiveAvgPool2d(1),
    nn.AdaptiveMaxPool2d((4, 3)),
])
def test_pooling(roundtrip, pool):
    m = nn.Sequential(nn.Conv2d(2, 4, 3), pool, nn.Flatten(), nn.LazyLinear(3))
    x = torch.randn(3, 2, 15, 14)
    m(x)
    roundtrip(m, x, input_dtype="float32")


@pytest.mark.parametrize("act", [
    nn.ReLU(), nn.ReLU6(), nn.LeakyReLU(0.2), nn.Hardtanh(-0.5, 0.7), nn.Sigmoid(), nn.Tanh(),
    nn.Hardsigmoid(), nn.Hardswish(), nn.SiLU(), nn.GELU(), nn.GELU(approximate="tanh"), nn.ELU(0.8),
])
def test_activations(roundtrip, act):
    m = nn.Sequential(nn.Linear(20, 30), act, nn.Linear(30, 5), type(act)() if not isinstance(
        act, (nn.LeakyReLU, nn.Hardtanh, nn.GELU, nn.ELU)) else act)
    roundtrip(m, torch.randn(6, 20) * 3, input_dtype="float32")


class Functional(nn.Module):
    """Functional calls, methods, scalar arithmetic and constants."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.scale = nn.Parameter(torch.rand(1, 8, 1, 1) + 0.5)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        x = self.conv(x)
        x = F.relu6(x) * 0.5 + 1.0
        x = x / 2.0
        x = 3.0 - x
        x = -x
        x = x * self.scale
        x = F.hardswish(x).clamp(min=-1.0, max=2.0)
        x = F.leaky_relu(x, 0.1).sigmoid()
        x = x.mean((2, 3))
        return F.log_softmax(self.fc(x), dim=1)


def test_functional_and_scalars(roundtrip):
    roundtrip(Functional(), torch.randn(4, 3, 9, 9), input_dtype="float32")


class Blocks(nn.Module):
    """Residual add, channel concat, squeeze-excitation multiply (both operand orders)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = rand_bn(nn.BatchNorm2d(8))
        self.a = nn.Conv2d(8, 8, 3, padding=1)
        self.b = nn.Conv2d(8, 4, 1)
        self.c = nn.Conv2d(8, 4, 3, padding=1)
        self.se1 = nn.Conv2d(8, 2, 1)
        self.se2 = nn.Conv2d(2, 8, 1)
        self.post_bn = rand_bn(nn.BatchNorm2d(8))       # after a concat: stays a separate op
        self.head = nn.Linear(8, 6)

    def forward(self, x):
        x = F.relu(self.bn(self.stem(x)))
        x = F.relu(x + self.a(x))                         # residual
        x = torch.cat([self.b(x), self.c(x)], dim=1)      # concat
        x = self.post_bn(x)
        s = torch.sigmoid(self.se2(F.relu(self.se1(F.adaptive_avg_pool2d(x, 1)))))
        x = s * x + x * s                                 # per-channel scale, both orders
        x = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        return torch.softmax(self.head(x), -1)


def test_blocks(roundtrip):
    res, rep = roundtrip(Blocks(), torch.randn(4, 3, 12, 12))
    kinds = [o["kind"] for o in res.info["ops"]]
    assert "affine" in kinds and "concat" in kinds and "mul" in kinds and "add" in kinds


def test_batchnorm1d_mlp(roundtrip):
    m = nn.Sequential(nn.Linear(16, 32), rand_bn(nn.BatchNorm1d(32)), nn.ReLU(), nn.Linear(32, 3))
    res, _ = roundtrip(m, torch.randn(8, 16))
    assert [o["kind"] for o in res.info["ops"]] == ["linear", "linear"]


def test_int8_weights(roundtrip):
    m = LeNet()
    x = torch.rand(10, 1, 28, 28)
    res, rep = roundtrip(m, x, weights="int8")
    f32 = retrobench.export(m, x, out_dir=res.out_dir.parent / "f32")
    assert res.info["jar_bytes"] < f32.info["jar_bytes"] / 2


def test_large_output_saves_top5(roundtrip):
    m = nn.Sequential(nn.Flatten(), nn.Linear(12, 300))
    res, rep = roundtrip(m, torch.randn(5, 3, 2, 2), max_outputs=100)
    assert rep.outputs is None and rep.top5 is not None and len(rep.top5[0]) == 5


# ---------------------------------------------------------------- torchvision models

tv = pytest.importorskip("torchvision")


@pytest.mark.slow
@pytest.mark.parametrize("factory, size", [
    (lambda: tv.models.resnet18(num_classes=10), 32),
    (lambda: tv.models.mobilenet_v2(num_classes=10, width_mult=0.5), 32),
    (lambda: tv.models.mobilenet_v3_small(num_classes=10), 32),
    (lambda: tv.models.squeezenet1_1(num_classes=10), 64),
    (lambda: tv.models.efficientnet_b0(num_classes=10), 32),
])
def test_torchvision(roundtrip, factory, size):
    torch.manual_seed(0)
    m = factory()
    for mod in m.modules():                   # make BatchNorm non-trivial
        if isinstance(mod, nn.BatchNorm2d):
            rand_bn(mod)
    # Conversion test: ResNet-18 and EfficientNet-B0 are too big for old phones, hence force=True.
    roundtrip(m.eval(), torch.randn(2, 3, size, size), profile_reps=0, force=True)


def test_unsupported_model_lists_problems(tmp_path):
    m = tv.models.shufflenet_v2_x0_5(num_classes=10)
    with pytest.raises(retrobench.UnsupportedModelError) as e:
        retrobench.export(m, torch.randn(2, 3, 32, 32), out_dir=tmp_path)
    assert "transpose" in str(e.value) or "chunk" in str(e.value)


def test_tuple_output_rejected(tmp_path):
    class Two(nn.Module):
        def forward(self, x):
            return x * 2, x * 3

    with pytest.raises(retrobench.UnsupportedModelError, match="single tensor"):
        retrobench.export(Two(), torch.randn(2, 4), out_dir=tmp_path)


def test_lstm_rejected(tmp_path):
    class R(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.LSTM(4, 4)

        def forward(self, x):
            return self.l(x)[0]

    with pytest.raises(retrobench.UnsupportedModelError):
        retrobench.export(R(), torch.randn(2, 3, 4), out_dir=tmp_path)
