# Try it: the camera and photos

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
* **Digit models.** For MNIST-style models (input `(1, 28, 28)`), pass
  `photo=dict(mean=..., std=..., digits=True)`. The phone then prepares a picture of a handwritten digit
  as the MNIST images were made: it inverts dark ink on light paper to a white digit on black, evens out
  the lighting, finds the digit (Otsu threshold, ignoring specks and the picture's edges), thickens thin
  pen strokes, fits it into 20x20 and centres it by its centre of mass in 28x28. Camera snapshots are
  taken at 640x480 when memory allows, and their centre square (80% of the short side) is used, as for
  photos bigger than 800x600. A model trained on plain MNIST then reads photos of digits on paper;
  `keypadml.prepare_photo(..., digits=True, camera=True)` reproduces these steps on the PC, bit for bit.
  If no digit is found, the phone says so.
* **The answer page** shows the picture the model saw, its answer in big type and how sure it is, and a
  bar per class: every class for up to 10 classes with short names (digits), the five most likely
  classes otherwise.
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
