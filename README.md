<p align="center">
  <img src="docs/logo.png" width="138" alt="keypadml logo: a pixel-art feature phone whose green screen shows a rising bar chart">
</p>

# keypadml

**Benchmark PyTorch CNNs on old Java ME phones.** keypadml turns a PyTorch model and a
small batch of test inputs into a `.jar` you install on a mid-2000s feature phone (Nokia
Series 40, Sony Ericsson, Samsung, … — anything with CLDC 1.1 and MIDP 2.0). The phone runs
the model on every input, times it, shows the results on screen and saves them as a JSON
file. Back on your computer,
`keypadml report` gives you **latency, accuracy, memory use, per-layer timings, and a
check that the phone computed the same outputs as PyTorch**.

<p align="center">
  <img src="docs/screenshots/nokia6600i_cifar10.png" height="300"
       alt="Nokia 6600i slide showing the results page of a CIFAR-10 ResNet-8: top-1 95%, median 8389 ms, parity OK, and eight test photos with their predicted classes">
  <img src="docs/screenshots/nokia6210_pets.png" height="300"
       alt="Nokia 6210 Navigator showing the results page of a cat-or-dog network at 88 by 88 pixels: a dog photo predicted as dog with 92%, median 1248 ms, parity OK">
  <img src="docs/screenshots/sonyericssonc902_pets.png" height="300"
       alt="Sony Ericsson C902 showing the results page of a cat-or-dog network at 96 by 96 pixels: a dog photo predicted as dog with 91%, median 6119 ms, parity OK">
  <img src="docs/screenshots/nokiae72_fmnist.png" height="300"
       alt="Nokia E72 showing the results page of a Fashion-MNIST LeNet: top-1 90%, median 121 ms, parity OK, and four clothing images with their predicted classes">
  <img src="docs/screenshots/nokiac7_mnist.png" height="300"
       alt="Nokia C7 showing the results page of an MNIST LeNet: top-1 100%, median 95 ms, parity OK, and four handwritten digits with their predicted classes">
</p>
<p align="center"><sub>Real phones, left to right: Nokia 6600i slide (CIFAR-10, ResNet-8), Nokia 6210 Navigator
(cat or dog, 88&nbsp;px), Sony Ericsson C902 (cat or dog, 96&nbsp;px), Nokia E72 (Fashion-MNIST, LeNet) and
Nokia C7 (MNIST, LeNet).</sub></p>

```python
import keypadml

result = keypadml.export(model, inputs, labels, out_dir="bench")   # -> bench/<name>.jar
print(result)                    # size, parameters, MACs, estimated heap, warnings
keypadml.verify(result)        # optional: run the phone's Java code on this PC first
```
```text
# install bench/<name>.jar on the phone, press Start, copy the results file back, then:
$ keypadml report kp_LeNet_123456.json --ref bench
```

Example output from `examples/mnist_lenet.py`, checked on a PC with `keypadml verify`
(on a phone, `device` shows the phone model and the times are the phone's):

```text
keypadml report: LeNet (model id 554f28fb7a9d)
  device     desktop JVM 18.0.2-ea (Linux)
  workload   100 inputs x 5 runs (+2 warm-up), input 1x28x28, batch 1, 61,706 parameters
  accuracy   top-1 97.00%, top-5 100.00%   (PyTorch on the PC: 97.00%)
  latency    median 0.0 ms, mean 0.4 ± 0.1 ms (95% CI), min 0, p90 1, max 2 ms
             first run 6 ms, model load 7 ms, 2283.11 inputs/s
  memory     heap 40960 KB, model + inputs 345 KB
  parity     OK: max relative difference 2.6e-07 over all outputs; same top-1 as the exported model 100%, as PyTorch 100%
```

No Java, Android SDK or J2ME toolkit is needed to make the jar: keypadml ships a small,
precompiled network interpreter, and your model travels inside the jar as data.

## Install

```bash
pip install keypadml           # Python >= 3.9, PyTorch >= 1.13
```

From a source checkout: `pip install .` (or `pip install -e ".[test]"` for development).

Optional: **Java 8 or newer** for `keypadml verify` (run the exported model on your PC
with the phone's code) and `keypadml emulate` (open it in MicroEmulator).

## Workflow

1. **Export.** `inputs` is an `(N, C, H, W)` or `(N, features)` batch, preprocessed exactly as
   the model expects (normalised, resized…). 20–100 inputs is typical; `labels` is optional.

   ```python
   inputs, labels = keypadml.sample(test_dataset, n=50)     # or your own tensors
   result = keypadml.export(model, inputs, labels, out_dir="bench", name="LeNet",
                              runs=5, warmup=2, profile_reps=5)
   ```
   Export checks that the converted graph reproduces PyTorch's outputs (it raises
   `ConversionCheckError` otherwise) and warns when the jar or the memory estimate is likely
   too big for older phones. A model that would need more than twice their memory (e.g. VGG16:
   about 550 MB) is refused with `ModelTooBigError`, which says what is too big; `force=True`
   builds it anyway.

2. **Check on the PC (optional, needs Java).** `keypadml verify bench` runs the jar's own
   Java code on your computer and compares every output with the reference.

3. **Install on the phone.** Copy `bench/<name>.jar` to the phone (USB mass storage, Bluetooth,
   or a memory card) and open it; or host the `.jad` + `.jar` on a web server for OTA install.
   Allow file access when the phone asks.

4. **Run.** Open the app, press **Start**, leave the phone alone until it finishes. The
   results page opens by itself, and the results file `kp_<name>_<number>.json` is saved on the
   memory card in `keypadml/<phone model>/` (e.g. `keypadml/Nokia6600i-1c/`, the name the phone
   gives itself), so one card can collect the results of several phones. A phone that cannot make
   folders saves at the top of the card (or in the phone memory). `phone_folder=False` saves at the
   top of the card.

   <p align="center">
     <img src="docs/screenshots/results-page.png" width="240"
          alt="Results page: top-1 97%, median time, parity OK, heap; a 4 by 3 grid of digits with the predicted class under each, one wrong in red">
   </p>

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
   `keypadml report kp_<name>_<number>.json --ref bench [--json out.json] [--layers-csv layers.csv]`.
   In Python: `rep = keypadml.report(path, ref="bench"); rep.latency(); rep.accuracy(); rep.to_dict()`.
   Results files from older jars (`rb_<name>_<number>.txt` and `.json`, made under the project's earlier
   name, retrobench) still work.
   The file format is in [`docs/results-format.md`](docs/results-format.md).

## Try it: the camera and photos

With `photo=`, an image model's jar can do more than measure: after the benchmark has saved its
results, the main menu offers **Try it: camera** and **Try it: load photo**. The phone takes a small snapshot (or opens
a photo from the memory card), turns it into the model's input, runs the model and shows the three
most likely classes, a picture of what the model saw, and how long each step took.

```python
result = keypadml.export(model, inputs, labels, out_dir="bench", class_names=["cat", "dog"],
                           photo=dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]))
```

* **Preparing a picture.** The centre of the picture, cut to the input's shape, is shrunk (or
  enlarged) by averaging, then normalised: `(pixel / 255 - mean) / std` per channel, grey for one
  channel. `keypadml.prepare_photo(image, input_shape, mean, std)` does exactly the same on the PC
  (the tests check that both give identical inputs), so you can measure your model's accuracy on
  photos prepared the phone's way before you go to the phone.
* **Memory.** A decoded picture takes 4 bytes per pixel of Java heap, next to the model. The phone
  checks the free memory before taking a snapshot or opening a photo, and says when a picture does
  not fit (and what size would) instead of crashing. The snapshot is the smallest of 160x120,
  320x240 and 640x480 that covers the input, or a smaller one if memory is short. The benchmark's
  test inputs are freed when Try it starts, so the results page then shows no pictures.
* **Big photos.** A photo that does not fit whole (a 5-megapixel photo would need 20 MB) is still
  used: if the small thumbnail that cameras store inside the photo (EXIF, usually 160x120) covers the
  input, that is used at once; otherwise keypadml's own JPEG decoder reads the photo at 1/2, 1/4 or
  1/8 of its size while decoding it, holding only one row of 8x8 blocks at a time (the smallest size
  that still covers the input, smaller if memory is short). The answer screen and the log say which
  was used. The decoder reads baseline JPEGs, which is what cameras write; for a progressive JPEG the
  thumbnail is used, or the phone asks for a smaller copy. Big PNGs must be made smaller first.
  `prepare_photo` matches the phone exactly for pictures it opens whole; a photo shrunk by the
  decoder differs by a few levels of 255 (the decoder is tested against libjpeg).
* **Speed** on a Nokia 6600i: the snapshot itself takes about
  5 s, and a CIFAR-10 ResNet-8 (32x32) answers 14.6 s after Snap, 8.8 s of it the model. A
  5-megapixel photo is prepared in 2.0 s from its thumbnail, or in 7-10 s by the decoder at 1/4 size;
  with the 304x304 Pets model the answer then comes after about 50 s, most of it the model.
* **A log of every try.** Each answer (or failure) is saved next to the results as
  `kp_<name>_try_<n>.json`: the answer and its probabilities, the picture size, the time for the
  picture, preparing it and the model, the free memory, and every step (camera locator, snapshot
  format). Plain JSON (`"format": "keypadml-tryit"`); `keypadml report` is for the benchmark file.
* **Phones.** The camera needs JSR-135 (MMAPI) and the photos JSR-75; phones without them still run
  the benchmark, without Try it. Newer Nokia Series 40 phones take snapshots only through
  `capture://image`, others through `capture://video`: the phone tries both. Unsigned apps make the
  phone ask before using the camera or reading files: answer yes.

## Examples

| Script | Data | Model | Jar | Accuracy | On a Nokia 6600i |
|---|---|---|---|---|---|
| `examples/mnist_lenet.py` → `examples/bench_lenet/` | MNIST digits, 100 in the jar | LeNet, 61,706 weights, 0.42 M multiply-adds | 279 KB | 97% on the 100 digits | measured: 317 ms per digit |
| `examples/cifar10_cnn.py` → `examples/bench_cifar10/` | CIFAR-10 colour photos (32 × 32, 10 classes), 50 in the jar, with class names | 3 conv blocks, 33,834 weights, 2.8 M multiply-adds | 298 KB | 77.9% on the 10,000 test photos (92% on the 50 in the jar, a small sample) | measured: 2.11 s per photo (median), 92% (same as PyTorch), parity 6.5e-7 |
| `examples/big_input.py` → `examples/bench_big256/` (and `--sizes 256 288`) | one CIFAR-10 photo enlarged to 256 × 256, a big input for a 2 MB heap (about 1.4 MB estimated) | stride-4 first layer, 24,570 weights, 41 M multiply-adds | 228 KB | 58.5% on the enlarged test set | measured: 34.8 s per image (36.1 s in an earlier run), same answer as PyTorch, parity 4.3e-7; 288 × 288: 41.3 s, 1,636 KB for model + inputs, parity 2.3e-7 |

<p align="center">
  <img src="docs/screenshots/results-page-cifar10.png" width="240"
       alt="Results page of the CIFAR-10 example: colour photos with class names, wrong ones in red such as cat (dog)">
</p>

Both scripts train the model (MNIST: 1–2 minutes on a CPU; CIFAR-10: a few minutes on a GPU),
export it, and check the jar on the PC with `keypadml verify`. Both download their dataset into
`examples/data/` the first time; pass `--data <folder>` to use a copy you already have. The
CIFAR-10 example passes `class_names`, so the phone's results page shows "cat", "ship" and so on
(above). Phone results: `tests/data/nokia6600i_lenet_v0.3.json` and
`tests/data/nokia6600i_cifar10_v0.3.json`, `tests/data/nokia6600i_big256_v0.3.json`, `tests/data/nokia6600i_big256_parts.json` and `tests/data/nokia6600i_big288_parts.json`.

**Speed differs between models.** On the Nokia 6600i, LeNet and CIFAR-10 (activations up to 80 KB) run
at 1.30–1.33 million multiply-adds per second, Big288 (1.3 MB of activations) at 1.25 and Big256 (1 MB)
at 1.13 and 1.18 in two runs. Bigger activations alone do not explain this: Big288 is faster than
Big256. The cause is not known (256 × 256 makes power-of-two feature maps, which can be unlucky for a
small CPU cache, but this is untested). Don't predict a time from multiply-adds to better than about 10–15%.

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
| latency | wall-clock ms per input (`System.currentTimeMillis`), `runs` times per input after `warmup` untimed runs; median, mean ± 95% CI (from all timed runs, pauses included; within this one benchmark run, repeats can differ by about 1%), min, p90, max, throughput |
| first run / load | the very first (cold) inference; time to load the model from the jar |
| accuracy | top-1 (and top-5 when there are more than 5 classes) of the phone's predictions; PyTorch's accuracy on the same inputs for comparison |
| parity | max \|phone − reference\| / max \|reference\|, where the reference is the exported model run in float64 on the PC; OK up to 1e-5 (a correct phone gives about 1e-6 or less). Checked on the phone itself (`embed_reference`) and again on the PC when the full outputs are available |
| per-layer | each operation repeated `profile_reps` times on input 0; ms per run, share of total, MMAC/s |
| memory | Java heap size and the heap taken by the model + inputs. When the heap growth is too low to be the model's, the report shows the heap in use after loading instead (model + inputs + about 25–30 KB of app on a Nokia 6600i); if even that is too low to be right, it says so |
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
| `force` | `False` | build the jar even when the memory estimate is more than twice the limit of old phones (about 3.7 MB); otherwise `export()` raises `ModelTooBigError` and writes no files |
| `phone_folder` | `True` | save the results file and Try it logs in `keypadml/<phone model>/` on the memory card; `False`: at its top |
| `photo` | none | `dict(mean=[…], std=[…])`, the normalisation the model was trained with: the phone then offers **Try it** (camera and photos) after the benchmark, see *Try it* above |

## Choosing the image size and the number of inputs

The phone always runs **one input at a time** (batch size 1). What you choose is the image size
`H × W` and the number of test inputs `N`. The image size decides how much memory **one run** needs;
`N` only adds the stored inputs and the results. Choose the image size first, then `N`.

**1. Find the memory budget.** The default, 1900 KB, is what `export()` warns above and suits a
phone with a 2 MB heap: a Nokia 6600i finished a run estimated at 1,972 KB. For another phone, run any
small benchmark on it, look at `heap_total` in the results file and leave about 150 KB of it for the
results page. Where the heap grows while the app runs, `heap_total` is too low: treat it as a safe
minimum and try bigger models.

**2. Find the largest image.** The memory needed, in bytes (default `input_dtype="uint8"`), is

```text
memory = 4 x parameters + 4 x activation floats + 64 KB        (weights, network buffers, app and loading;
                                                                export() uses more above 46 layers)
       + N x ( C x H x W                                       (one stored input)
             + 4 x (outputs + 1)                               (the PC's outputs)
             + 6 x (27 + 8 x runs + 13 x outputs)              (results text, for up to max_outputs outputs)
             + 8 x runs + 100 )                                (times and answers)
```

Use `4 x N x C x H x W` for `input_dtype="float32"`. `weights="int8"` makes the jar smaller but not the
memory: weights are float32 in the phone's memory. In a fully convolutional model the buffers grow with `H x W`, so
doubling the side takes 4 times the buffers and 4 times the computing time. You need not work the
buffers out by hand: let `export()` do it. Untrained weights are fine, as memory does not depend on
their values. The model must accept different sizes (e.g. `AdaptiveAvgPool2d` before the last layer).

```python
import tempfile, warnings
import torch, keypadml

BUDGET = 1900 * 1024        # bytes of Java heap you can use
SPEED = 1.3e6               # multiply-adds per second (1.3e6: Nokia 6600i; yours is in the report)
warnings.simplefilter("ignore")

for size in (32, 64, 96, 128, 144, 160):
    with tempfile.TemporaryDirectory() as d:
        info = keypadml.export(model, torch.rand(1, 3, size, size), out_dir=d).info
    per_input = info["heap_per_input_bytes"]
    n_max = max(0, (BUDGET - (info["heap_estimate_bytes"] - per_input)) // per_input)
    print(f"{size}x{size}: {info['heap_estimate_bytes'] / 1024:.0f} KB for one input, "
          f"memory allows N <= {n_max}, {info['macs'] / SPEED:.1f} s per run")
```

For the CIFAR-10 network of `examples/cifar10_cnn.py` (with an adaptive pooling layer) this gives:

| Input | 1 input | Memory allows N ≤ | 50 inputs | Time per image on a Nokia 6600i (estimate, ~1.3 MMAC/s) |
|---|---|---|---|---|
| 32×32 | 280 KB | 374 | 493 KB | 2.2 s (measured: 2.1 s) |
| 64×64 | 529 KB | 103 | 1,183 KB | 8.6 s |
| 96×96 | 944 KB | 34 | 2,333 KB: does not fit | 19 s |
| 128×128 | 1,525 KB | 8 | 3,943 KB: does not fit | 35 s |
| 144×144 | 1,878 KB | 1 | does not fit | 44 s |
| 160×160 | does not fit | 0 | does not fit | |

`N ≤ 0` means that size does not fit even once. To go bigger, shrink the image early in the model
(a stride-2 or stride-4 first layer, fewer channels): that is how `examples/big_input.py` fits
256 × 256 in 1.4 MB.

**3. Choose N.** Use the smallest of these three limits:

| Limit | Rule |
|---|---|
| Memory | `n_max` from step 2. With many outputs (100 or more) the results text takes most of it: pass a smaller `max_outputs` (e.g. 10) so only the top 5 are saved |
| Jar size | about 30 KB + 4 bytes per parameter (1 with `weights="int8"`) + `N x C x H x W`; compression usually makes it smaller. Stay under the phone's limit (Nokia 6600i: 4 MB installs; some older phones: 1 MB or 300 KB) |
| Time | `(warmup + runs x N + profile_reps + 1) x time per image`. Example: 50 CIFAR-10 photos, `runs=3`, `warmup=1`, `profile_reps=2`: 154 × 2.1 s ≈ 5.4 minutes |

`N = 1` is enough to measure latency: pass `inputs[:1], labels[:1]` and raise `runs`. The phone then
shows that image large on the results page. Accuracy needs more: with 100 inputs
one input is one percentage point, so 20–100 is a check that the phone agrees with PyTorch, not a
measurement of the model's accuracy.

**4. Check it.** Export with the chosen size and `N`; `print(result)` shows the memory, and
`export()` warns and says how many inputs fit if it is too much. These are estimates: the phone
decides. If it says *Out of memory*, halve `N` first; if `N` is already 1, use a smaller image.

## Limits of old phones

* **Memory.** Java heaps were often 1–4 MB. Weights are held as float32 in RAM (also with
  `weights="int8"`): 4 KB for every 1,000 parameters. `export()` prints an estimate of the peak, and
  warns above 1.9 MB.
* **Loading.** A Nokia 6600i holds every jar file the app opens whole in the Java heap, so the jar
  stores its data in 32 KB parts and the app opens one at a time.
* **Jar size.** The limit depends on the phone. A Nokia 6600i installs a 4 MB jar from its memory card
  (tested with a padded LeNet jar: same speed); some older phones refuse 1 MB or even 300 KB. Use
  `weights="int8"` and fewer inputs if yours refuses.
* **Floating point.** CLDC 1.1 is required (CLDC 1.0 has no floats). Many of these CPUs emulate
  floating point in software, which is itself something worth measuring.
* **Big images.** Memory grows with the image area: see
  [Choosing the image size and the number of inputs](#choosing-the-image-size-and-the-number-of-inputs).

## Benchmark results

Twenty benchmark jars ran on each phone, the same jars byte for byte (`runs=5`, `warmup=1`, float32
weights, real test inputs). The table shows the **median time per input** for five of them, and for
every phone:

| Phone | Platform | Java heap | MNIST, LeNet | Keywords, DS-CNN | CIFAR-10, ResNet-8 | Pets 88 px | Pets 304 px | Speed | Most heap used | Parity |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Nokia 6600i slide** | Series 40 6th Ed. | 2 MB, fixed | 303 ms | 1.89 s | 8.39 s | 3.29 s | 40.8 s | 1.41 | 1,838 KB | ✅ 20/20 |
| **Nokia 6210 Navigator** | S60 3rd Ed. FP2 | grows on demand | 417 ms | 2.68 s | 12.0 s | 4.54 s | 61.7 s | 0.94 | 1,926 KB | ✅ 20/20 |
| **Nokia E72** | S60 3rd Ed. FP2 | grows on demand | 121 ms | 743 ms | 3.50 s | 1.42 s | 16.6 s | 3.47 | 1,932 KB | ✅ 20/20 |
| **Nokia C7** | Symbian^3 | grows on demand | 96 ms | 573 ms | 2.71 s | 1.05 s | 13.0 s | 4.43 | 1,926 KB | ✅ 20/20 |

* **Speed:** million multiply-adds per second on the largest jar (Pets 304 px, 57.7 M multiply-adds).
* **Most heap used:** the Java heap in use with the Pets 304 px model and its input loaded.
* **Parity:** jars whose outputs match PyTorch: the same top-1 class for every input, relative
  difference at most 7.2e-6.

All results (image sizes, five architectures at 88 × 88, nine tasks), accuracies and notes:
[docs/benchmark-results.md](docs/benchmark-results.md). Results files: `results/<phone>/`.
The Sony Ericsson C902 has not run the session yet.

## How it works

`export()` traces the model with `torch.fx`, converts it to a small list of operations (folding
BatchNorm, fusing activations, planning reusable buffers), and writes `model.bin`, `inputs.bin`
and `bench.cfg` (plus `ref.bin` for the phone's own parity check and the optional
`classes.bin`) into a jar next to a precompiled, preverified Java runtime (`java/phone/kp`,
CLDC 1.1 / MIDP 2.0, about 30 KB in the jar). `reference.npz` and `export.json` in the output folder hold what
`report` needs. File formats are documented in `src/keypadml/serialize.py` and
`docs/results-format.md`.

## Licence

keypadml is Apache-2.0. It does not bundle third-party tools: `keypadml emulate` downloads
MicroEmulator (LGPL-2.1+ or Apache-2.0) from Maven Central on first use, and the runtime build
script downloads ProGuard (GPL-2.0, used as a separate tool) and the CLDC/MIDP API jars. Jars
you export contain your model's weights and your inputs, so their licences apply to them: check
before publishing jars built from restricted datasets. `keypadml emulate` makes its screen-size
profile from MicroEmulator's own device file at run time. "Java" and other names are trademarks
of their owners; keypadml is not affiliated with them.

## Citing

See `CITATION.cff`.
