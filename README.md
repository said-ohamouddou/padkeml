<p align="center">
  <img src="docs/logo.png" width="138" alt="retrobench logo: a pixel-art feature phone whose green screen shows a rising bar chart">
</p>

# retrobench

**Benchmark PyTorch CNNs on old Java ME phones.** retrobench turns a PyTorch model and a
small batch of test inputs into a `.jar` you install on a mid-2000s feature phone (Nokia
Series 40, Sony Ericsson, Samsung, … — anything with CLDC 1.1 and MIDP 2.0). The phone runs
the model on every input, times it, shows the results on screen and saves them as a JSON
file. Back on your computer,
`retrobench report` gives you **latency, accuracy, memory use, per-layer timings, and a
check that the phone computed the same outputs as PyTorch**.

```python
import retrobench

result = retrobench.export(model, inputs, labels, out_dir="bench")   # -> bench/<name>.jar
print(result)                    # size, parameters, MACs, estimated heap, warnings
retrobench.verify(result)        # optional: run the phone's Java code on this PC first
```
```text
# install bench/<name>.jar on the phone, press Start, copy the results file back, then:
$ retrobench report rb_LeNet_123456.json --ref bench
```

Example output from `examples/mnist_lenet.py`, checked on a PC with `retrobench verify`
(on a phone, `device` shows the phone model and the times are the phone's):

```text
retrobench report: LeNet (model id 554f28fb7a9d)
  device     desktop JVM 18.0.2-ea (Linux)
  workload   100 inputs x 5 runs (+2 warm-up), input 1x28x28, batch 1, 61,706 parameters
  accuracy   top-1 97.00%, top-5 100.00%   (PyTorch on the PC: 97.00%)
  latency    median 0.0 ms, mean 0.4 ± 0.1 ms (95% CI), min 0, p90 1, max 2 ms
             first run 6 ms, model load 7 ms, 2283.11 inputs/s
  memory     heap 40960 KB, model + inputs 345 KB
  parity     OK: max relative difference 2.6e-07 over all outputs; same top-1 as the exported model 100%, as PyTorch 100%
```

No Java, Android SDK or J2ME toolkit is needed to make the jar: retrobench ships a small,
precompiled network interpreter, and your model travels inside the jar as data.

## Install

```bash
pip install retrobench           # Python >= 3.9, PyTorch >= 1.13
```

From a source checkout: `pip install .` (or `pip install -e ".[test]"` for development).

Optional: **Java 8 or newer** for `retrobench verify` (run the exported model on your PC
with the phone's code) and `retrobench emulate` (open it in MicroEmulator).

## Workflow

1. **Export.** `inputs` is an `(N, C, H, W)` or `(N, features)` batch, preprocessed exactly as
   the model expects (normalised, resized…). 20–100 inputs is typical; `labels` is optional.

   ```python
   inputs, labels = retrobench.sample(test_dataset, n=50)     # or your own tensors
   result = retrobench.export(model, inputs, labels, out_dir="bench", name="LeNet",
                              runs=5, warmup=2, profile_reps=5)
   ```
   Export checks that the converted graph reproduces PyTorch's outputs (it raises
   `ConversionCheckError` otherwise) and warns when the jar or the memory estimate is likely
   too big for older phones.

2. **Check on the PC (optional, needs Java).** `retrobench verify bench` runs the jar's own
   Java code on your computer and compares every output with the reference.

3. **Install on the phone.** Copy `bench/<name>.jar` to the phone (USB mass storage, Bluetooth,
   or a memory card) and open it; or host the `.jad` + `.jar` on a web server for OTA install.
   Allow file access when the phone asks.

4. **Run.** Open the app, press **Start**, leave the phone alone until it finishes. The
   results page opens by itself, and the results file `rb_<name>_<number>.json` is saved to the
   memory card (or the phone memory).

   <img src="docs/screenshots/results-page.png" width="240" align="right"
        alt="Results page: top-1 97%, median time, parity OK, heap; a 4 by 3 grid of digits with the predicted class under each, one wrong in red">

   **The results page** shows the main numbers at the top (top-1 accuracy, median and first-run
   time, the parity check, memory), then the test inputs as small pictures with the model's
   answer under each: **green** when it is right, **red** with a red frame when it is wrong
   (the true class in brackets when it fits), white when the input has no label. Press
   left/right (or 4/6) for the next inputs. Inputs that are not images, such as feature vectors,
   are listed as text. Pass `class_names=[...]` to `export()` to show names instead of class
   numbers. On screens under 240 pixels high the numbers are on the first page only. A benchmark
   with **a single input** shows it large instead, with the predicted class, the true class and
   the five most likely classes with their probabilities.

   The phone checks its own outputs against the PC's (embedded in the jar), so the parity line
   is right even before you copy anything back. From the main screen, *Results* opens the page
   again, *Show file* shows the saved JSON (useful on phones without file access), and
   *Save again* retries saving.

5. **Copy the results file to the computer** (USB mass storage, Bluetooth or the memory card)
   and run
   `retrobench report rb_<name>_<number>.json --ref bench [--json out.json] [--layers-csv layers.csv]`.
   In Python: `rep = retrobench.report(path, ref="bench"); rep.latency(); rep.accuracy(); rep.to_dict()`.
   Results files from older jars (`rb_<name>_<number>.txt`, retrobench 0.1–0.2) still work.
   The file format is in [`docs/results-format.md`](docs/results-format.md).

## Examples

| Script | Data | Model | Jar | Accuracy | On a Nokia 6600i |
|---|---|---|---|---|---|
| `examples/mnist_lenet.py` → `examples/bench_lenet/` | MNIST digits, 100 in the jar | LeNet, 61,706 weights, 0.42 M multiply-adds | 281 KB | 97% on the 100 digits | measured: 317 ms per digit |
| `examples/cifar10_cnn.py` → `examples/bench_cifar10/` | CIFAR-10 colour photos (32 × 32, 10 classes), 50 in the jar, with class names | 3 conv blocks, 33,834 weights, 2.8 M multiply-adds | 294 KB | 77.9% on the 10,000 test photos (92% on the 50 in the jar, a small sample) | measured: 2.11 s per photo (median), 92% (same as PyTorch), parity 6.5e-7 |
| `examples/big_input.py` → `examples/bench_big256/` (and `--sizes 256 288`) | one CIFAR-10 photo enlarged to 256 × 256, the biggest colour input that fits in about 1.5 MB | stride-4 first layer, 24,570 weights, 41 M multiply-adds | 218 KB | 58.5% on the enlarged test set | measured: 36.1 s per image (1.13 MMAC/s), same answer as PyTorch, parity 4.3e-7 (288 × 288: a probe just over the limit) |

<img src="docs/screenshots/results-page-cifar10.png" width="240" align="right"
     alt="Results page of the CIFAR-10 example: colour photos with class names, wrong ones in red such as cat (dog)">

Both scripts train the model (MNIST: 1–2 minutes on a CPU; CIFAR-10: a few minutes on a GPU),
export it, and check the jar on the PC with `retrobench verify`. Both download their dataset into
`examples/data/` the first time; pass `--data <folder>` to use a copy you already have. The
CIFAR-10 example passes `class_names`, so the phone's results page shows "cat", "ship" and so on
(right). Phone results: `tests/data/nokia6600i_lenet_v0.3.json` and
`tests/data/nokia6600i_cifar10_v0.3.json` and `tests/data/nokia6600i_big256_v0.3.json`.

**Speed drops with big activations.** On the Nokia 6600i, LeNet and CIFAR-10 (activations up to
80 KB) run at 1.30–1.33 million multiply-adds per second; Big256 (1 MB of activations) at 1.13,
about 15% slower per multiply-add, in every convolution. A likely reason is the phone's small CPU
cache, which 1 MB arrays don't fit in; these runs alone can't prove it.

**Pauses on the Nokia 6600i.** Some timed runs take 0.3–0.8 s longer than the rest, usually 10–11 s
apart: 21 of 150 runs for CIFAR-10, 5 of 500 for LeNet (mostly in the first minute). They do not
depend on the input (every CIFAR-10 photo's median is between 2,103 and 2,143 ms) and happen
between screen updates, so they come from the phone itself, such as its own background work or Java
memory clean-up; the results can't tell which. Quote the median, which they don't change; the mean
is about 3% higher.

<br clear="right">

## What gets measured

| Field | Meaning |
|---|---|
| latency | wall-clock ms per input (`System.currentTimeMillis`), `runs` times per input after `warmup` untimed runs; median, mean ± 95% CI, min, p90, max, throughput |
| first run / load | the very first (cold) inference; time to load the model from the jar |
| accuracy | top-1 (and top-5 when there are more than 5 classes) of the phone's predictions; PyTorch's accuracy on the same inputs for comparison |
| parity | max \|phone − reference\| / max \|reference\|, where the reference is the exported model run in float64 on the PC; OK below 1e-3. Checked on the phone itself (`embed_reference`) and again on the PC when the full outputs are available |
| per-layer | each operation repeated `profile_reps` times on input 0; ms per run, share of total, MMAC/s |
| memory | Java heap size and the heap taken by the model + inputs. Some phones (Series 40) report heap figures that can't be right; then the report says so and shows the least the model needs and the export's estimate |
| device | `microedition.platform`, configuration, profiles |

**For good measurements:** phone clocks often tick in 1–16 ms steps, so small models need more
`runs`; keep the phone idle, charged, with other apps closed; report the device and firmware.
The phone updates its progress screen only between timed runs (at most every 5 s) and waits for
the redraw to finish, so screen drawing is not counted in the times.

## Supported models

Anything traceable by `torch.fx` built from:

| | |
|---|---|
| convolution | `Conv2d` (stride, padding incl. `"same"`/`"valid"`, dilation, groups, depthwise), `F.conv2d` |
| dense | `Linear` |
| normalisation | `BatchNorm2d/1d` (folded into the preceding conv/linear when possible) |
| activations | ReLU, ReLU6, LeakyReLU, Hardtanh, clamp, Sigmoid, Tanh, Hardsigmoid, Hardswish, SiLU, GELU (exact and tanh), ELU |
| pooling | Max/Avg pooling (padding, dilation, `ceil_mode`, `count_include_pad`, `divisor_override`), adaptive avg/max, `mean` over H,W |
| structure | residual `+`, per-channel `*` (squeeze-excitation), `torch.cat` on channels, scalar `+ - * /`, Flatten/view/reshape, Dropout, Identity, torchvision stochastic depth |
| heads | Softmax, LogSoftmax |

Tested end to end (PyTorch → jar → phone code) on LeNet-style nets and torchvision's
ResNet-18, MobileNet V2/V3-small, SqueezeNet 1.1 and EfficientNet-B0. Unsupported models fail
at export with a list of the layers that cannot run (e.g. ShuffleNet's channel shuffle uses
`transpose`). Inputs are batch-1 tensors `(C, H, W)` or `(features,)`; the model must return
one tensor.

## Export options

| option | default | |
|---|---|---|
| `runs` | 5 | timed runs per input |
| `warmup` | 1 | untimed runs on input 0 before timing |
| `profile_reps` | 5 | repetitions per layer for per-layer timing (0 = off) |
| `weights` | `"float32"` | `"int8"`: per-output-channel int8 weights, ~4x smaller jar (computation stays float32; accuracy of the rounded model is reported) |
| `input_dtype` | `"uint8"` | `"float32"` to store inputs exactly (4x larger); with uint8 the reference uses the rounded inputs too |
| `max_outputs` | 100 | larger outputs are saved as top-5 only |
| `embed_reference` | `"auto"` | PC outputs in the jar for the on-phone check: `"full"`, `"top1"` (agreement only), `"none"`; auto = full when N × classes ≤ 20000 |
| `name` | class name | shown on the phone and in the results file name |
| `class_names` | none | one name per output (e.g. `["cat", "dog", …]`), shown on the phone's results page instead of class numbers |

## Limits of old phones

* **Memory.** Java heaps were often 1–4 MB. Weights are held as float32 in RAM (also with
  `weights="int8"`), so roughly ≤ 300k parameters fit on many phones. `export()` prints an
  estimate.
* **Jar size.** Many phones refuse jars over 1 MB (some 300 KB). Use `weights="int8"` and
  fewer inputs.
* **Floating point.** CLDC 1.1 is required (CLDC 1.0 has no floats). Many of these CPUs emulate
  floating point in software, which is itself something worth measuring.
* **Big images: benchmark a single one.** The phone keeps every embedded input in memory, and
  the activations grow with the image area. Old phones have about 1.5 MB to spare (a Nokia 6600i
  has 2 MB, about 1.7 MB free at the start), so with big inputs pass just one:
  `export(model, inputs[:1], labels[:1], ...)`. The phone then times that one image `runs` times
  and shows it large on the results page. `export()` warns when the benchmark needs more than
  1.5 MB and says how many inputs fit. For example, the CIFAR-10 network of
  `examples/cifar10_cnn.py` (with an adaptive pooling layer for bigger inputs) needs about:

  | Input | 50 inputs | 1 input | Time per image on a Nokia 6600i (estimate, ~1.3 MMAC/s) |
  |---|---|---|---|
  | 32×32 | 426 KB | 279 KB | 2.2 s (measured: 2.1 s) |
  | 64×64 | 1,116 KB | 528 KB | 8.6 s |
  | 96×96 | 2,266 KB | 943 KB | 19 s |
  | 128×128 | 3,876 KB | 1,524 KB | 35 s |

  Beyond that even one input does not fit: shrink the image early in the model (a stride-2 first
  layer, fewer channels) or use a smaller input.

## Tested phones

Real phones only (emulators and `retrobench verify` on a PC don't count). All rows run the same
jar, `examples/bench_lenet/LeNet.jar` (made by `examples/mnist_lenet.py`: LeNet, 61,706
parameters, 0.42 M multiply-adds per input, float32 weights, 100 MNIST inputs, model id
`554f28fb7a9d`), so the numbers can be compared. The jar was rebuilt for 0.3 (results page,
JSON file) with the same model and inputs; the code that is timed did not change, so results
from 0.2 and 0.3 jars can be compared.

| Phone | Firmware, Java | Status | Median latency | Accuracy, parity | Notes | retrobench | Results file |
|---|---|---|---|---|---|---|---|
| Nokia 6600i slide (Series 40) | 36.16, CLDC 1.1 / MIDP 2.1 | ✅ works | 317 ms per input (3.1 inputs/s); first run 344 ms, load 130 ms | top-1 97% (same as PyTorch); max relative difference 2.6e-7 | 2 MB heap, but its heap figures can't be measured (see [Limits](#limits-of-old-phones)); convolutions run at about 1.3 MMAC/s; jar 281 KB installs fine | 0.2.0 | [`tests/data/nokia6600i_lenet_v0.2.txt`](tests/data/nokia6600i_lenet_v0.2.txt) |
| Nokia 6600i slide (Series 40) | 36.16, CLDC 1.1 / MIDP 2.1 | ✅ works | 321 ms per input (3.1 inputs/s); first run 343 ms, load 122 ms | top-1 97% (same as PyTorch); max relative difference 2.6e-7 | same phone with the 0.3 jar (results page, JSON file): within about 1% of the 0.2 run | 0.3.0 | [`tests/data/nokia6600i_lenet_v0.3.json`](tests/data/nokia6600i_lenet_v0.3.json) |

Status: ✅ works · ⚠️ runs with problems (say which in Notes) · ❌ does not run.

**Not tested yet:** other Nokia Series 40 phones, Nokia/Symbian S60, Sony Ericsson, Samsung,
LG, Motorola. Phones with only CLDC 1.0 cannot run retrobench (no floating point).

**Add your phone:** install `examples/bench_lenet/LeNet.jar` (use this jar rather than
re-running the example, which retrains the model and may change it slightly), press Start, and
send the results file (or a photo of the results page) in an issue or pull request. Please include the
phone model and firmware. A pull request can add the file to `tests/data/` and a row to this
table. If the jar does not install or the app fails, that is worth a row too: write down the
error message.

## How it works

`export()` traces the model with `torch.fx`, converts it to a small list of operations (folding
BatchNorm, fusing activations, planning reusable buffers), and writes `model.bin`, `inputs.bin`
and `bench.cfg` (plus `ref.bin` for the phone's own parity check and the optional
`classes.bin`) into a jar next to a precompiled, preverified Java runtime (`java/phone/rb`,
CLDC 1.1 / MIDP 2.0, about 30 KB in the jar). `reference.npz` and `export.json` in the output folder hold what
`report` needs. File formats are documented in `src/retrobench/serialize.py` and
`docs/results-format.md`.

## Development

```bash
pip install -e ".[test]"
pytest                                   # the model tests need Java 8+ (skipped otherwise)
python scripts/build_runtime.py          # after editing java/: needs a JDK 8
python scripts/make_icon.py              # redraws the logo (needs Pillow)
```

The logo (`src/retrobench/_runtime/icon.png`, 46 × 46) is the app's icon in the phone's menu and
on its start screen; `docs/logo.png` is the same picture 4 × larger.

## Licence

retrobench is Apache-2.0. It does not bundle third-party tools: `retrobench emulate` downloads
MicroEmulator (LGPL-2.1+ or Apache-2.0) from Maven Central on first use, and the runtime build
script downloads ProGuard (GPL-2.0, used as a separate tool) and the CLDC/MIDP API jars. Jars
you export contain your model's weights and your inputs, so their licences apply to them: check
before publishing jars built from restricted datasets. `retrobench emulate` makes its screen-size
profile from MicroEmulator's own device file at run time. "Java" and other names are trademarks
of their owners; retrobench is not affiliated with them.

## Citing

See `CITATION.cff`.
