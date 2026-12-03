# Changelog

## 0.4.0 (2026-12-03)

* **Try it reads handwritten digits.** `export(..., photo=dict(mean=..., std=..., digits=True))` for
  MNIST-style (1, 28, 28) models: the phone finds the digit in a camera snapshot or photo and makes it an
  MNIST digit (inverted to white on black, lighting evened out, thin strokes thickened, fitted into 20x20
  and centred by mass) before the model reads it, so a model trained on plain MNIST reads digits written
  on paper. Snapshots are taken at 640x480 when memory allows. `keypadml.prepare_photo(..., digits=True,
  camera=True)` and `keypadml.photo.prepare_digit` reproduce it on the PC, bit for bit (tested against
  the phone's Java code). The steps are those of TinySCAN (MIT licence, Said Ohamouddou).
* **New Try it answer page:** what the model saw, the answer in big type, how sure it is, and a bar per
  class (every class for up to 10 short class names, the five most likely otherwise).

## 0.3.2 (2026-12-03)

* README: the quick-start example now makes a jar with Try it (camera and photos), trained on
  dark-on-white digits so that a photo of a digit written on paper is read. No change to the library.

## 0.3.1 (2026-12-03)

* README: a complete quick-start example (MNIST, a small CNN, one epoch of training, export and
  check on the PC), shorter overview, and links that work on PyPI. No change to the library.

## 0.3.0 (2026-12-03)

* **Benchmark results on real phones.** The 20 benchmark jars ran on a Nokia 6600i slide, 6210 Navigator,
  E72 and C7; the results files are in `results/<phone model>/` and summarised in the README and
  `docs/benchmark-results.md`.
* **New name: keypadml** (was retrobench, a name other projects use). The package, the command and
  the import are `keypadml`; the jar's classes are in package `kp`; files are saved as
  `kp_<name>_<n>.json` in `keypadml/<phone model>/` on the memory card, with the format
  `"keypadml-results"`. Files from jars made under the earlier name (`rb_*.json`, `rb_*.txt`,
  `"retrobench-results"`) are still read.
* **Far too big models are refused.** When the memory estimate is more than twice the limit of old
  phones (about 3.7 MB), `export()` raises `ModelTooBigError` (saying whether the weights or the
  activations are too big) and writes no files; `force=True` builds the jar anyway. Between the limit
  and twice it, it warns as before.
* **One folder per phone.** Results files and Try it logs are saved in `keypadml/<phone model>/` on
  the memory card (the model as the phone names itself, e.g. `Nokia6600i-1c`), so one card can collect
  several phones' results. `export(..., phone_folder=False)` keeps the old place, the top of the card.
* **Try it: the camera and photos.** `export(..., photo=dict(mean=..., std=...))` lets an image model's
  jar classify a camera snapshot or a photo from the memory card after the benchmark, showing the top
  classes, what the model saw and how long it took. Memory is checked before every picture. The phone's
  preparation is reproduced exactly by the new `keypadml.prepare_photo`. Camera and file code is
  loaded only when used, so phones without JSR-135 or JSR-75 still run the benchmark. Tested on a
  Nokia 6600i (`capture://image`, `encoding=image/jpeg`): 14.6 s from Snap to the answer with a CIFAR-10
  ResNet-8.
  Photos too big to open whole (camera photos of several megapixels) are read from their EXIF thumbnail,
  or by keypadml's own JPEG decoder at 1/2, 1/4 or 1/8 size (`java/phone/kp/Jpeg.java`), which holds
  one row of blocks at a time. Each try is saved as `kp_<name>_try_<n>.json`.
* **Loading takes about half the memory.** Some phones (Nokia 6600i) hold an opened jar file whole in
  the Java heap, so loading needed the weights twice. The jar now stores `model.bin`, `inputs.bin` and
  `ref.bin` in 32 KB parts, opened one at a time. The data itself and the model ids are unchanged.
  `load_ms` now includes opening the model, so it cannot be compared with older jars, and `verify`
  runs only the new layout. The example jars are rebuilt with the same models and inputs. On a Nokia
  6600i the largest float32 model that ran went from 230,348 to 486,306 weights.
* **Memory estimate.** `export()` now counts the PC's outputs and the results text, warns above
  1.9 MB (was 1.5), and its warning says whether the weights or the activations are too big. The out-of-memory message on the
  phone and the jar-size warning are corrected too (a Nokia 6600i installs 4 MB).
* **Report: memory.** When the heap growth can't be the model's, the report shows the heap in use after
  loading. This works for existing results files: it was "NOT MEASURABLE" before.
* **Report: the ± of the mean was too small.** It came from the per-input medians, which hide the
  phone's pauses (LeNet on a Nokia 6600i: ± 0.2 ms, now ± 3.1 ms). Medians are unchanged.
* **Faster convolutions, same results.** The general convolution applies each weight along output rows
  ("weight-stationary"); every output adds the same terms in the same order, so outputs are bit for bit
  the same (150 random networks and all example jars). On a PC in interpreter mode it takes 10-32% less
  time (LeNet, CIFAR-10, Pets 304). Times measured with earlier jars can't be compared with new ones.
  The 1x1 convolution no longer skips zero weights, so speed no longer depends on weight values.
* Clean-up: unused fields and QR-code leftovers removed; one parity constant and one memory line on the
  phone; weights and reference freed before the results text; phone classes built without debug data
  (about 9% smaller); `export.json` no longer has `torch_accuracy_float_inputs`.
* `benchmarks/pets.py`: trains and exports the Pets jars of `docs/benchmark-plan.md`.
* **Parity limit 1e-5** (was 1e-3): a single wrong weight in LeNet gave 7e-4 and passed. Correct runs on a
  Nokia 6600i give about 1e-6 or less.
* README: how to choose the image size and the number of inputs.
* **Results page on the phone.** When the run ends the phone shows the main numbers (top-1,
  median and first-run time, parity, memory) and the test inputs as small pictures with the
  model's answer: green when right, red (true class in brackets) when wrong. Left/right pages
  through the inputs; non-image inputs are listed as text. `export(class_names=[...])` shows
  names instead of class numbers.
* **JSON results file.** The phone saves `kp_<name>_<n>.json` (results format version 2,
  `docs/results-format.md`). `keypadml report` reads it and still reads the `.txt` files of
  0.1–0.2 jars.
* **QR codes removed** (phone QR pages, `keypadml scan`, the `scan` extra and OpenCV). The jar's
  runtime is about 7 KB smaller.
* **`keypadml emulate` shows the real layout.** MicroEmulator's `--resizableDevice` kept the
  app's drawing area at 176×176; emulate now makes a device profile of the requested size.
* `bench.cfg` carries `input_shape`, so the phone knows the inputs are images.
* **CIFAR-10 example** (`examples/cifar10_cnn.py`): a small colour-photo CNN (2.8 M multiply-adds,
  77.9% on the CIFAR-10 test set) exported with its class names.
* **Single big images.** With one input the results page shows it large, with the five most likely
  classes and their probabilities. `export()` says how many inputs fit, or that even one does not.
* The results page, the phone's summary, the JSON file and `keypadml report` show the input
  shape and batch size (e.g. `Input 3x32x32, batch 1, 50 x 3 runs`).
* **Less memory for big inputs.** The phone writes each input straight into the network's input
  buffer instead of copying it in (4 bytes per input value saved, and the copy is no longer timed);
  the export's heap estimate now matches what the phone needs.
* **Big-input example** (`examples/big_input.py`): one 256 × 256 colour photo, with a
  stride-4 first layer; `--sizes 256 288` adds a bigger one.
* **Logo.** A pixel-art icon (an old phone with a benchmark chart on its screen) in every jar:
  shown in the phone's app menu and on the start screen. `scripts/make_icon.py` draws it.

## 0.2.0 (unreleased)

From the first run on a real Nokia 6600i slide:
* **Clean timings.** 0.1 jars updated the progress screen every 4 inputs; the phone redrew it in the
  background *during the next timed run* (+60 ms there, and ~300-700 ms pauses about every 11 s).
  Now the screen is updated at most every 5 s, only between timed runs, and the benchmark waits
  for the redraw and collects garbage before timing resumes. Results files say `timing=isolated`;
  `retrobench report` adds a note to files from older jars.
* **Memory.** Some phones (Series 40) report heap figures that cannot hold the model. The phone
  now also writes the least the model + inputs can take (`heap_model_min_bytes`); when the
  measurement is below it, the phone and `retrobench report` say "not measurable" and show the
  lower bound and the export's estimate instead of a wrong number.
* QR data pages carry both (older pages still decode).

## 0.1.0 (unreleased)

First version: `export`, `verify`, `emulate`, `report`, `sample`; CLI `retrobench report | verify | emulate | info`.
Conv/linear/BatchNorm/activation/pooling/residual/concat/squeeze-excitation support; float32 or int8 weights;
uint8 or float32 inputs; per-layer timing; parity check against a float64 reference.
Results as QR codes on the phone (plain-text summary + complete data pages), `retrobench scan`
(webcam, images or scanned texts), and an on-phone parity check against reference outputs embedded in the jar.
