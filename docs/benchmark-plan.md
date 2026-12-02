# Benchmark plan (fixed)

Same jars, byte for byte, on every phone. First phone: Nokia 6600i slide.
Phones: Nokia 6600i slide, Sony Ericsson C902, Nokia E72, Nokia 6210 Navigator, Nokia C7.

**Settings for every jar:** `runs=5`, `warmup=1`, `profile_reps=1`, float32 weights, uint8 inputs.
**Inputs:** real test-set inputs only, chosen by a fixed seed; trained weights only.
**One session per phone:** restart, 2 minutes' wait, charger, no calls or USB; every jar once, in number order.

| # | Jar | Dataset | Input | Inputs in the jar |
|---|---|---|---|---|
| 01-06 | `01_pets_s4_96`, `02_pets_s4_128`, `03_pets_s4_192`, `04_pets_s4_256`, `05_pets_s4_288`, `06_pets_s4_304` | Pets (cat/dog) | 3xSxS | 1 |
| 07 | `07_pets_cnn3_144` | Pets | 3x144x144 | 1 |
| 08 | `08_pets_res8_88` | Pets | 3x88x88 | 1 |
| 09 | `09_pets_mbv1_176` | Pets | 3x176x176 | 1 |
| 10 | `10_pets_s8_328` | Pets | 3x328x328 | 1 |
| 11 | `11_mnist_lenet_28` | MNIST | 1x28x28 | 20 |
| 12 | `12_kws_dscnn_49x10` | Speech Commands | 1x49x10 | 20 |
| 13 | `13_pets_mbv1_96` | Pets | 3x96x96 | 20 |

| 15 | `15_cifar_res8_32` | CIFAR-10 | 3x32x32 | 20 |
| 16 | `16_c100_res8_32` | CIFAR-100 (100 classes) | 3x32x32 | 20 |
| 17 | `17_fmnist_lenet_28` | Fashion-MNIST | 1x28x28 | 20 |
| 18 | `18_svhn_cnn3_32` | SVHN | 3x32x32 | 20 |
| 19 | `19_gtsrb_cnn3_32` | GTSRB (43 classes) | 3x32x32 | 20 |
| 20 | `20_har_cnn1_1x128` | UCI-HAR (motion sensors, 6 classes) | 9x1x128 | 20 |
| 21 | `21_mnist_mlp_28` | MNIST, fully connected (no convolutions) | 1x28x28 | 20 |

Jars 15-21 were added later (`benchmarks/small.py`); 14 is the Stage 1 test only and is never reused.
The session runs 01-13 and 15-21 in number order: 20 jars, about 1 h 40 of running on a Nokia 6600i.

**Stage 1 (before the session):** `06_pets_s4_304`, then `14_pets_s4_320`; stop at the first Out of memory.
If 304 fails, sizes are reduced to estimates of 1,700 KB or less, once, before the session.

**Valid results:** keep every complete run, slow ones included. Repeat a jar only if it was interrupted, the file is
missing, or parity failed. Report the median and the pauses; one session per phone, so differences under about 5%
are not interpreted. Accuracy is PyTorch's on the full test set; the phone's few inputs only check parity.

**Names:** `NN_dataset_model_size`, lowercase, at most 20 characters; a number is never reused.
Diagnostic jars (`Pad*`, `W*`, `Big*`, `00_blind_*`) are not part of the results.

Image sizes, memory and times are estimates except where a phone file confirms them.

**Try it:** the Pets jars (01-10, 13) and 15, 16, 18, 19 are made with `photo=` (the training
normalisation), so after the benchmark they classify a camera snapshot or a photo. Try it runs only
after the results file is saved and does not change the benchmark; it is not part of the session.

**Session 1 on the Nokia 6600i (2026-12-02), a pilot:** jars 01-13 and 15-19 ran with the runtime before
Try it (`results/nokia6600i/session1/`). All jars are rebuilt with Try it and every phone, the 6600i
included, runs the full session again with the same new jars.

**Session 2 on the Nokia 6600i, interrupted:** jars 01-05 ran with the Try it jars made before the
project's rename (`results/nokia6600i/session2_partial/`; 01 and 02 were saved twice, the same run).
Every phone, the 6600i included, runs the full session with the keypadml jars; their results are saved
on the memory card in `keypadml/<phone model>/`.

## Notes for the write-up

- **Making the jars:** `benchmarks/pets.py`, `benchmarks/mnist.py`, `benchmarks/kws.py`. Each refuses to train
  again over saved weights (GPU training is not bit-reproducible); `--export-only` makes the same jar from the
  weights. Each jar's `train.json` records the recipe, the test inputs in the jar (indices, files), the
  accuracies, the git commit and the scripts' checksums.
- **Accuracy** is PyTorch's on the whole test split, with float inputs. The phone gets uint8 inputs; parity is
  checked against the model run on those uint8 inputs. For Speech Commands, uint8 features change the test
  accuracy from 94.78% to 94.68%.
- **Speech Commands is not MLPerf Tiny's test set:** the 12 classes are the same, but unknown and silence clips
  (about 10% each) are chosen here, test silence comes only from `white_noise.wav` (100% right), and the features
  use 40 ms windows. Accuracy without silence: 94.20%. Don't compare with MLPerf Tiny numbers one to one.
- **Pets ladder (jars 01-06):** the stride-4 network sees 40 x 40 pixels per feature, so accuracy falls as the
  photo grows (84.2% at 96 px to 80.2% at 304 px). These jars measure time and memory against size. Training uses
  crops from photos resized to 9/8 of the size; testing uses the photo resized to the size.
- **Pets classes are unbalanced** (68% dogs): report the balanced accuracy too.
