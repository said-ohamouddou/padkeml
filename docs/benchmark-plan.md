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

**Stage 1 (before the session):** `06_pets_s4_304`, then `14_pets_s4_320`; stop at the first Out of memory.
If 304 fails, sizes are reduced to estimates of 1,700 KB or less, once, before the session.

**Valid results:** keep every complete run, slow ones included. Repeat a jar only if it was interrupted, the file is
missing, or parity failed. Report the median and the pauses; one session per phone, so differences under about 5%
are not interpreted. Accuracy is PyTorch's on the full test set; the phone's few inputs only check parity.

**Names:** `NN_dataset_model_size`, lowercase, at most 20 characters; a number is never reused.
Diagnostic jars (`Pad*`, `W*`, `Big*`, `00_blind_*`) are not part of the results.

Image sizes, memory and times are estimates except where a phone file confirms them.
