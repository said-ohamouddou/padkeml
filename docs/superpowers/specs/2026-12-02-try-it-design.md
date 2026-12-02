# "Try it": classify a camera snapshot or a photo on the phone

## Why
Benchmark numbers show that an old phone *can* run a model; a phone that names what its camera sees
shows that it is a usable AI device (the paper's motivation: access and reuse). The user accepted
rebuilding all 20 benchmark jars and rerunning every phone for it.

## What
After the benchmark has saved its results, an image jar offers **Try: camera** and **Try: photo**.
The phone takes a small snapshot (or opens a photo from the memory card), resizes it like the
training images, runs the jar's own model and shows the top classes, a picture of what the network
saw, and the time from capture to answer. One model per jar: choosing a model is choosing a jar.

Non-goals: several models per jar; microphone or sensor input; changing the benchmark itself
(its timings, results file and screens stay as they are).

## Decisions
- `export(..., photo=dict(mean=[...], std=[...]))` turns it on: input = (pixel/255 - mean) / std per
  channel, as torchvision's Normalize. Inputs must be (C, H, W) with C = 1 (grey) or 3 (RGB).
  Without `photo`, the jar is as before (no Try it).
- Resize, the same on phone and PC (`retrobench.prepare_photo`, `java/phone/rb/Photo.java`), integer
  maths so both give identical inputs: centre crop to the input's aspect ratio, then each target pixel
  is the average of its box of source pixels (at least one pixel: also enlarges).
  Checked against the training pipelines on 400 Pets photos: within about 1 point of accuracy.
- Memory, measured on the Nokia 6600i: a decoded picture costs 4 bytes per pixel of Java heap.
  The phone checks the free heap *before* taking a snapshot or opening a photo and explains when it
  does not fit, instead of crashing. Snapshot size: the smallest of 160x120 / 320x240 / 640x480 that
  covers the input, else the largest that fits. Photos: size read from the file header first.
  The benchmark's test inputs (kept for the results page) are released when Try it starts.
- Camera: locators `capture://image` (newer Nokia S40: the only one that takes snapshots),
  `capture://video`; snapshot encodings in Nokia (`encoding=image/jpeg`) and standard (`encoding=jpeg`)
  spelling. MMAPI and JSR-75 code sits in classes loaded only when used, so phones without them
  still install and run the benchmark.
- Benchmark scripts: Pets (all), CIFAR-10/100, SVHN, GTSRB jars get `photo`; MNIST, Fashion-MNIST,
  MLP, KWS and HAR do not.

## Approaches considered
1. Separate demo jar, benchmark jars untouched: no rerun needed, but two jars per model. Dropped once
   the user accepted the rerun.
2. **Try it inside every benchmark jar (chosen)**: one jar, the benchmark first, then the demo.
3. One app with several models and a model menu: does not fit 2 MB next to big models.

Spike: `jar_size_tests/camera_spike` (throwaway), run on the 6600i 2026-12-02: Cam96 10.6 s, ResNet-8
88 78.5 s, Pets 304 47.7 s from capture to answer; snapshots take 5-8 s on that phone.
