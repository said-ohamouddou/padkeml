# "Try it": classify a camera snapshot or a photo on the phone

## Why
Benchmark numbers show that an old phone *can* run a model; a phone that names what its camera sees
shows that it is a usable AI device. Try it adds that end-to-end use to the benchmark jars, and
measures it: the time from taking a picture to the answer.

## What
After the benchmark has saved its results, an image jar offers **Try it: camera** and
**Try it: load photo** (short labels "Camera" and "Load photo"). The phone takes a small snapshot, or
opens a photo from its files, prepares it like the training images, runs the jar's own model and
shows the top three classes, a picture of what the model saw, and the time of each step. Each try is
saved as `rb_<name>_try_<n>.json` (format `retrobench-tryit`). One model per jar: choosing a model is
choosing a jar.

Non-goals: several models per jar; microphone or sensor input; any change to the benchmark itself
(its timings, results file and screens).

## Decisions
- **Turning it on.** `export(..., photo=dict(mean=[...], std=[...]))`: input = (pixel / 255 - mean) / std
  per channel, as torchvision's Normalize. Inputs must be (C, H, W) with C = 1 (grey) or 3 (RGB).
  Without `photo`, the jar has no Try it. The values go into `bench.cfg` as exact float32 numbers.
- **Preparing a picture**, the same on phone and PC (`java/phone/rb/Photo.java`,
  `retrobench.prepare_photo`), in integer maths so both give identical inputs: centre crop to the
  input's aspect ratio, then each input pixel is the average of its box of picture pixels (at least
  one pixel, so small pictures are enlarged), grey for one channel, then the normalisation.
- **Memory.** A decoded picture takes 4 bytes per pixel of Java heap, next to the model. Before every
  picture the phone checks that the memory it needs can be allocated, and explains instead of
  crashing when it cannot. The benchmark's test inputs are freed when Try it starts.
- **Camera.** The snapshot is the smallest of 160x120, 320x240 and 640x480 that covers the input, else
  the largest that fits. Locators `capture://image` (the only one newer Nokia Series 40 phones accept
  for snapshots), then `capture://video`; formats in Nokia (`encoding=image/jpeg`) and JSR-135
  (`encoding=jpeg`) spelling. A refused permission is not asked again.
- **Big photos.** A photo too big to open whole is read in one pass over its header (size, EXIF
  thumbnail, decoding tables), then: the EXIF thumbnail if it covers the input; else
  `java/phone/rb/Jpeg.java`, a baseline JPEG decoder that shrinks at 1/2, 1/4 or 1/8 while decoding
  (an integer inverse DCT on the lowest frequencies of each 8x8 block) and holds one row of blocks at
  a time; else the thumbnail anyway (e.g. for a progressive JPEG). The file is opened once.
- **Optional APIs.** The camera (JSR-135, `Camera`) and the files (JSR-75, `Card`) are loaded by name
  only when used, so phones without them still install the jar and run the benchmark.
- **Benchmark scripts.** The Pets, CIFAR-10/100, SVHN and GTSRB jars are made with `photo`; MNIST,
  Fashion-MNIST, the MLP, keyword spotting and HAR are not.

## Approaches considered
1. A separate demo jar next to each untouched benchmark jar: no new benchmark session needed, but two
   jars per model.
2. **Try it inside every benchmark jar (chosen)**: one jar, the benchmark first, then Try it. All
   phones run the benchmark session with the new jars.
3. One app with several models and a model menu: does not fit 2 MB next to the big models.

## Testing
- `tests/test_photo.py`: Java and Python preparation identical bit for bit (several shapes, grey,
  enlarging); the decoder against libjpeg for 4:4:4, 4:2:2, 4:2:0 and grey at every scale, restart
  markers, progressive files refused with their size and thumbnail still read; EXIF thumbnails in both
  byte orders; `bench.cfg` settings; the report's message for a Try it log.
- On a phone: the logs in `results/nokia6600i/tryit/` (camera, thumbnail, decoder, small photo).
