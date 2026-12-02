# Benchmark plan (fixed)

Same jars, byte for byte, on every phone. First phone: Nokia 6600i slide.
Phones: Nokia 6600i slide, Sony Ericsson C902, Nokia E72, Nokia 6210 Navigator, Nokia C7.

**Settings for every jar:** `runs=5`, `warmup=1`, `profile_reps=1`, float32 weights, uint8 inputs.
**Inputs:** real test-set inputs only, chosen by a fixed seed; trained weights only.
**One session per phone:** restart, 2 minutes' wait, charger, no calls or USB; every jar once, in number order.

Three groups, each answering one question:

| Group | # | Jar | Dataset | Input | Inputs in the jar |
|---|---|---|---|---|---|
| A. Image size: one network, 96 to 304 pixels | 01-06 | `01_pets_s4_96`, `02_pets_s4_128`, `03_pets_s4_192`, `04_pets_s4_256`, `05_pets_s4_288`, `06_pets_s4_304` | Pets (cat/dog) | 3xSxS | 1 |
| B. Architecture: five networks, all at 88 x 88 | 22 | `22_pets_s4_88` (stride-4 net, as in A) | Pets | 3x88x88 | 1 |
| | 23 | `23_pets_cnn3_88` (three conv blocks, VGG-like) | Pets | 3x88x88 | 1 |
| | 08 | `08_pets_res8_88` (ResNet-8, residual) | Pets | 3x88x88 | 1 |
| | 24 | `24_pets_mbv1_88` (MobileNet V1, depthwise) | Pets | 3x88x88 | 1 |
| | 25 | `25_pets_s8_88` (stride-8 first layer) | Pets | 3x88x88 | 1 |
| C. Tasks and data types | 11 | `11_mnist_lenet_28` | MNIST | 1x28x28 | 20 |
| | 12 | `12_kws_dscnn_49x10` | Speech Commands (audio) | 1x49x10 | 20 |
| | 15 | `15_cifar_res8_32` | CIFAR-10 | 3x32x32 | 20 |
| | 16 | `16_c100_res8_32` | CIFAR-100 (100 classes) | 3x32x32 | 20 |
| | 17 | `17_fmnist_lenet_28` | Fashion-MNIST | 1x28x28 | 20 |
| | 18 | `18_svhn_cnn3_32` | SVHN | 3x32x32 | 20 |
| | 19 | `19_gtsrb_cnn3_32` | GTSRB (43 classes) | 3x32x32 | 20 |
| | 20 | `20_har_cnn1_1x128` | UCI-HAR (motion sensors, 6 classes) | 9x1x128 | 20 |
| | 21 | `21_mnist_mlp_28` | MNIST, fully connected (no convolutions) | 1x28x28 | 20 |

Group B uses 88 x 88, the largest size at which all five networks fit a 2 MB Java heap (ResNet-8 needs
about 1.8 MB there, 2.1 MB at 96), so the networks differ only in their design. Jar 08 belongs to it.
Jars 07, 09, 10 and 13 (the same networks at different sizes, and MobileNet with 20 photos) ran in
session 1 and are retired; 14 is the Stage 1 test only. A number is never reused.
The session runs the 20 jars in number order (01-06, 08, 11, 12, 15-25).

**Stage 1 (before the session):** `06_pets_s4_304`, then `14_pets_s4_320`; stop at the first Out of memory.
If 304 fails, sizes are reduced to estimates of 1,700 KB or less, once, before the session.

**Valid results:** keep every complete run, slow ones included. Repeat a jar only if it was interrupted, the file is
missing, or parity failed. Report the median and the pauses; one session per phone, so differences under about 5%
are not interpreted. Accuracy is PyTorch's on the full test set; the phone's few inputs only check parity.

**Names:** `NN_dataset_model_size`, lowercase, at most 20 characters; a number is never reused.
Diagnostic jars (`Pad*`, `W*`, `Big*`, `00_blind_*`) are not part of the results.

Image sizes, memory and times are estimates except where a phone file confirms them.

**Try it:** the Pets jars (01-06, 08, 22-25) and 15, 16, 18, 19 are made with `photo=` (the training
normalisation), so after the benchmark they classify a camera snapshot or a photo. Try it runs only
after the results file is saved and does not change the benchmark; it is not part of the session.

**Session 1 on the Nokia 6600i (2026-12-02), a pilot:** jars 01-13 and 15-19 ran with the runtime before
Try it (`results/nokia6600i/session1/`). All jars are rebuilt with Try it and every phone, the 6600i
included, runs the full session again with the same new jars.

**Session 2 on the Nokia 6600i, interrupted:** jars 01-05 ran with the Try it jars made before the
project's rename (`results/nokia6600i/session2_partial/`; 01 and 02 were saved twice, the same run).
Every phone, the 6600i included, runs the full session with the keypadml jars (group B at one size);
their results are saved on the memory card in `keypadml/<phone model>/`.

## Notes for the write-up

- **Making the jars:** `benchmarks/pets.py`, `benchmarks/mnist.py`, `benchmarks/kws.py`, `benchmarks/small.py`. Each refuses to train
  again over saved weights (GPU training is not bit-reproducible); `--export-only` makes the same jar from the
  weights. Each jar's `train.json` records the recipe, the test inputs in the jar (indices, files), the
  accuracies, the git commit and the scripts' checksums.
- **Accuracy** is PyTorch's on the whole test split, with float inputs. The phone gets uint8 inputs; parity is
  checked against the model run on those uint8 inputs. For Speech Commands, uint8 features change the test
  accuracy from 94.78% to 94.68%.
- **Speech Commands is not MLPerf Tiny's test set:** the 12 classes are the same, but unknown and silence clips
  (about 10% each) are chosen here, test silence comes only from `white_noise.wav` (100% right), and the features
  use 40 ms windows. Accuracy without silence: 94.20%. Don't compare with MLPerf Tiny numbers one to one.
- **Why these groups:** A varies only the image size, B only the network (at one size), C the task and the
  kind of data (images, audio, motion signals; 10 to 100 classes; with and without convolutions). The 20
  inputs of the jars in C check parity on real inputs; latency does not depend on the input's content.
- **Pets ladder (jars 01-06):** the stride-4 network sees 40 x 40 pixels per feature, so accuracy falls as the
  photo grows (84.2% at 96 px to 80.2% at 304 px). These jars measure time and memory against size. Training uses
  crops from photos resized to 9/8 of the size; testing uses the photo resized to the size.
- **Pets classes are unbalanced** (68% dogs): report the balanced accuracy too.
