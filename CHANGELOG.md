# Changelog

## 0.3.0 (unreleased)

* **Results page on the phone.** When the run ends the phone shows the main numbers (top-1,
  median and first-run time, parity, memory) and the test inputs as small pictures with the
  model's answer: green when right, red (true class in brackets) when wrong. Left/right pages
  through the inputs; non-image inputs are listed as text. `export(class_names=[...])` shows
  names instead of class numbers.
* **JSON results file.** The phone saves `rb_<name>_<n>.json` (results format version 2,
  `docs/results-format.md`). `retrobench report` reads it and still reads the `.txt` files of
  0.1–0.2 jars.
* **QR codes removed** (phone QR pages, `retrobench scan`, the `scan` extra and OpenCV). The jar's
  runtime is about 7 KB smaller.
* **`retrobench emulate` shows the real layout.** MicroEmulator's `--resizableDevice` kept the
  app's drawing area at 176×176; emulate now makes a device profile of the requested size.
* `bench.cfg` carries `input_shape`, so the phone knows the inputs are images.
* **CIFAR-10 example** (`examples/cifar10_cnn.py`): a small colour-photo CNN (2.8 M multiply-adds,
  77.9% on the CIFAR-10 test set) exported with its class names.
* **Single big images.** With one input the results page shows it large, with the five most likely
  classes and their probabilities. `export()` warns above 1.5 MB of heap (a Nokia 6600i has about
  1.7 MB free) and says how many inputs fit, or that even one does not.
* The results page, the phone's summary, the JSON file and `retrobench report` show the input
  shape and batch size (e.g. `Input 3x32x32, batch 1, 50 x 3 runs`).
* **Less memory for big inputs.** The phone writes each input straight into the network's input
  buffer instead of copying it in (4 bytes per input value saved, and the copy is no longer timed);
  the export's heap estimate now matches what the phone needs.
* **Big-input example** (`examples/big_input.py`): one 256 × 256 colour photo, the largest that
  fits in about 1.5 MB, with a stride-4 first layer; `--sizes 256 288` adds a probe just over the limit.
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
