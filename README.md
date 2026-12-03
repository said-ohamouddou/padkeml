<p align="center">
  <img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/logo.png" width="138" alt="keypadml logo: a pixel-art feature phone whose green screen shows a rising bar chart">
</p>

<h1 align="center">keypadml</h1>

<p align="center"><b>Run and benchmark PyTorch CNNs on old Java ME feature phones.</b></p>

<p align="center">
  <a href="https://pypi.org/project/keypadml/"><img src="https://img.shields.io/pypi/v/keypadml" alt="PyPI version"></a>
  <a href="https://doi.org/10.5281/zenodo.24794291"><img src="https://img.shields.io/badge/paper-10.5281%2Fzenodo.24794291-b31b1b" alt="Paper: DOI 10.5281/zenodo.24794291"></a>
  <a href="https://doi.org/10.5281/zenodo.24793227"><img src="https://img.shields.io/badge/code%20DOI-10.5281%2Fzenodo.24793227-blue" alt="Code: DOI 10.5281/zenodo.24793227"></a>
  <a href="https://github.com/said-ohamouddou/padkeml/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <a href="https://hits.sh/github.com/said-ohamouddou/padkeml/"><img src="https://hits.sh/github.com/said-ohamouddou/padkeml.svg?label=visits&color=blue" alt="Visits"></a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/nokia6600i_cifar10.png" height="300"
       alt="Nokia 6600i slide showing the results page of a CIFAR-10 ResNet-8: top-1 95%, median 8389 ms, parity OK, and eight test photos with their predicted classes">
  <img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/nokia6210_pets.png" height="300"
       alt="Nokia 6210 Navigator showing the results page of a cat-or-dog network at 88 by 88 pixels: a dog photo predicted as dog with 92%, median 1248 ms, parity OK">
  <img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/sonyericssonc902_pets.png" height="300"
       alt="Sony Ericsson C902 showing the results page of a cat-or-dog network at 96 by 96 pixels: a dog photo predicted as dog with 91%, median 6119 ms, parity OK">
  <img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/nokiae72_fmnist.png" height="300"
       alt="Nokia E72 showing the results page of a Fashion-MNIST LeNet: top-1 90%, median 121 ms, parity OK, and four clothing images with their predicted classes">
  <img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/nokiac7_mnist.png" height="300"
       alt="Nokia C7 showing the results page of an MNIST LeNet: top-1 100%, median 95 ms, parity OK, and four handwritten digits with their predicted classes">
</p>
<p align="center"><sub>Nokia 6600i slide · Nokia 6210 Navigator · Sony Ericsson C902 · Nokia E72 · Nokia C7</sub></p>

keypadml turns a PyTorch model and a few test inputs into a `.jar` file for any phone with
**CLDC 1.1 and MIDP 2.0** (Nokia Series 40 and S60, Sony Ericsson, Samsung, …). On the phone, the app:

- runs the model on every input and **times** each run;
- **checks** that its outputs match PyTorch's;
- shows the results on screen and **saves** them as a JSON file.

Back on your computer, `keypadml report` gives you latency, accuracy, memory, per-layer times
and the parity check. No Java toolkit is needed: the jar contains a small precompiled
interpreter, and your model travels inside it as data.

## Install

```bash
pip install keypadml        # Python 3.9+, PyTorch 1.13+
```

Optional: Java 8 or newer, to test a jar on your PC (`keypadml verify`) or in an emulator
(`keypadml emulate`).

## Quick start

A complete example: dataset, CNN, training and export (needs `pip install keypadml torchvision`).

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import keypadml

# 1. Dataset: MNIST handwritten digits (downloaded on first run), with small random shifts
train = datasets.MNIST("data", train=True, download=True, transform=transforms.Compose([
    transforms.RandomAffine(10, translate=(0.08, 0.08), scale=(0.9, 1.1)), transforms.ToTensor()]))
test = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())

# 2. A small CNN: two conv blocks and a classifier
model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 8 x 14 x 14
    nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 16 x 7 x 7
    nn.Flatten(), nn.Linear(16 * 7 * 7, 10),
)

# 3. Train for 5 epochs (about a minute on a CPU)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loader = torch.utils.data.DataLoader(train, batch_size=64, shuffle=True)
x_test, y_test = next(iter(torch.utils.data.DataLoader(test, batch_size=len(test))))
for epoch in range(5):
    for x, y in loader:
        opt.zero_grad()
        F.cross_entropy(model(x), y).backward()
        opt.step()
    with torch.no_grad():
        acc = (model(x_test).argmax(1) == y_test).float().mean()
    print(f"epoch {epoch + 1}: test accuracy {acc:.1%}")

# 4. Export the model with 20 test digits to bench/MNIST.jar
inputs, labels = keypadml.sample(test, n=20)
result = keypadml.export(model.eval(), inputs, labels, out_dir="bench", name="MNIST",
                         class_names=[str(d) for d in range(10)],
                         photo=dict(mean=[0.0], std=[1.0], digits=True))  # Try it: photos of digits
print(result)               # jar size, parameters, multiply-adds, memory estimate
keypadml.verify(result)     # optional (needs Java): run the phone's code on this PC
```

**Run it on the phone.** Copy `bench/MNIST.jar` to the phone, open it and press **Start**. The
results are saved on the memory card in `keypadml/<phone model>/`. Then choose **Try it: camera** and
photograph a digit written on paper: with `digits=True` the phone finds the digit in the picture and
makes it an MNIST digit (white on black, thick strokes, fitted and centred) before the model reads it,
so a model trained on plain MNIST reads real handwriting. The answer page shows what the model saw,
its answer and a bar for each digit.

**Read the report** on your computer. Here is a real Nokia 6600i run of a LeNet (shortened):

```text
$ keypadml report kp_LeNet_123456.json --ref bench

keypadml report: LeNet (model id 554f28fb7a9d)
  device     Nokia6600i-1c/36.16  [CLDC-1.1, MIDP-2.1]
  workload   100 inputs x 5 runs (+2 warm-up), input 1x28x28, batch 1, 61,706 parameters
  accuracy   top-1 97.00%, top-5 100.00%   (PyTorch on the PC: 97.00%)
  latency    median 321.0 ms, mean 325.2 ± 3.1 ms (95% CI), min 317, p90 324, max 772 ms
             first run 343 ms, model load 122 ms, 3.07 inputs/s
  memory     heap 2048 KB, 364 KB in use after loading
  parity     OK: max relative difference 2.6e-07, same top-1 as PyTorch 100%
  slowest layers (ms per run):
       183.00   57.4%  conv         conv2  1.31 MMAC/s
        93.00   29.2%  conv         conv1  1.26 MMAC/s
```

## On the phone

What the app looks like, step by step: the benchmark, its results, then **Try it** with a photo from the
memory card. (Screenshots from the MicroEmulator phone emulator on a PC, so the times are the PC's.)

<table align="center">
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/emulator_1_benchmark.png" width="200" alt="Benchmark running: Running 100/300 with a progress bar"><br><sub>1. The benchmark runs</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/emulator_2_results.png" width="200" alt="Results page: top-1 90%, median time, parity OK, and the test photos with their predicted classes, one wrong in red"><br><sub>2. The results page</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/emulator_3_tryit_menu.png" width="200" alt="Menu with Save again, Show file, Exit, Camera and Load photo"><br><sub>3. Menu: Try it options</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/emulator_4_load_photo.png" width="200" alt="Photo browser listing digit4.jpg, digit7.jpg, ship.jpg, car.jpg and horse.jpg"><br><sub>4. Load photo: pick a photo</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/emulator_5_answer_digit.png" width="200" alt="Answer page of a digit model: the prepared 28x28 digit, a large 4, 93% sure, and a bar per digit"><br><sub>5. Answer: digit model</sub></td>
    <td align="center"><img src="https://raw.githubusercontent.com/said-ohamouddou/padkeml/main/docs/screenshots/emulator_6_answer_cifar.png" width="200" alt="Answer page of a CIFAR-10 model: the photo, automobile, 77% sure, and the five most likely classes"><br><sub>6. Answer: CIFAR-10 model</sub></td>
  </tr>
</table>

## Results on real phones

The same 20 benchmark jars ran on four phones. Median time per input:

| Phone | MNIST LeNet | Keyword spotting | CIFAR-10 ResNet-8 | Pets 304 px | Speed (M multiply-adds/s) |
|---|---:|---:|---:|---:|---:|
| Nokia 6600i slide (2008) | 303 ms | 1.89 s | 8.39 s | 40.8 s | 1.41 |
| Nokia 6210 Navigator (2008) | 417 ms | 2.68 s | 12.0 s | 61.7 s | 0.94 |
| Nokia E72 (2009) | 121 ms | 743 ms | 3.50 s | 16.6 s | 3.47 |
| Nokia C7 (2010) | 96 ms | 573 ms | 2.71 s | 13.0 s | 4.43 |

- **Every run matched PyTorch:** all 80 runs gave the same top-1 class, with outputs within 7.2e-6.
- **Time follows multiply-adds:** each phone has one speed, so you can predict a model's time before
  installing it.
- **Memory is the limit:** a 2 MB heap fits colour images up to about 300 × 300.

Full tables (image size, five architectures, nine tasks): [docs/benchmark-results.md](https://github.com/said-ohamouddou/padkeml/blob/main/docs/benchmark-results.md).
Raw files: [`results/`](https://github.com/said-ohamouddou/padkeml/tree/main/results/).

## Features

- **Supported layers:** convolutions (including depthwise), linear, batch norm (folded), pooling,
  residual additions, concatenation, squeeze-excitation and common activations. Tested with LeNet,
  ResNet, MobileNet V2/V3, SqueezeNet and EfficientNet-B0.
- **Memory check before you install:** `export()` estimates the phone's memory, warns above 1.9 MB
  and refuses models that need more than twice that.
- **Results page on the phone:** test inputs as pictures with the predicted class, green when right
  and red when wrong.
- **Try it:** image models can also classify a **camera snapshot** or a **photo** from the memory card,
  with an answer page showing what the model saw, its answer and a bar per class; digit models
  (`digits=True`) find and prepare a handwritten digit first.
  See [docs/try-it.md](https://github.com/said-ohamouddou/padkeml/blob/main/docs/try-it.md).

## Documentation

| | |
|---|---|
| [User guide](https://github.com/said-ohamouddou/padkeml/blob/main/docs/guide.md) | Workflow, examples, export options, supported models, choosing image size and number of inputs, limits of old phones |
| [Try it](https://github.com/said-ohamouddou/padkeml/blob/main/docs/try-it.md) | Camera and photo mode |
| [Benchmark results](https://github.com/said-ohamouddou/padkeml/blob/main/docs/benchmark-results.md) | All results on the four phones |
| [Benchmark plan](https://github.com/said-ohamouddou/padkeml/blob/main/docs/benchmark-plan.md) | How the 20 benchmark jars were made and run |
| [Results file format](https://github.com/said-ohamouddou/padkeml/blob/main/docs/results-format.md) | The JSON file the phone saves |

## Licence

Apache-2.0. `keypadml emulate` downloads MicroEmulator on first use, and the runtime build script
downloads ProGuard and the CLDC/MIDP API jars; none of them is bundled. Jars you export contain your
model's weights and inputs, so check their licences before sharing them. "Java" and other names are
trademarks of their owners.

## How to cite

The paper describing keypadml and the benchmark is available at
[doi.org/10.5281/zenodo.24794291](https://doi.org/10.5281/zenodo.24794291). If you use keypadml in your
research, please cite it:

```bibtex
@misc{ohamouddou_2026_24794291,
  author       = {Ohamouddou, Said and
                  El Afia, Hanaa and
                  El Afia, Abdellatif and
                  Chiheb, Raddouane},
  title        = {keypadml: run and benchmark PyTorch CNNs on old
                   Java ME feature phones
                  },
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24794291},
  url          = {https://doi.org/10.5281/zenodo.24794291},
}
```

The software itself (code, benchmark results) is archived as
[doi.org/10.5281/zenodo.24793227](https://doi.org/10.5281/zenodo.24793227).
The same information is in [`CITATION.cff`](https://github.com/said-ohamouddou/padkeml/blob/main/CITATION.cff)
(GitHub's "Cite this repository" button).
