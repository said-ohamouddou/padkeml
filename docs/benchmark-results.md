# Benchmark results

The full results of the 20 benchmark jars (`bench/`, made by `benchmarks/`; plan in
[benchmark-plan.md](benchmark-plan.md)). Each phone ran every jar once, the same jars byte for byte,
with `runs=5`, `warmup=1`, `profile_reps=1`, float32 weights and real test inputs (uint8). The
results files are in `results/<phone>/`, as the phones saved them, with their `SHA256SUMS`.

| Phone | Platform, firmware | Java |
|---|---|---|
| Nokia 6600i slide | Series 40 6th Edition, 36.16 | CLDC 1.1 / MIDP 2.1, 2 MB heap, fixed |
| Nokia 6210 Navigator | S60 3rd Edition FP2 (3.2) | CLDC 1.1 / MIDP 2.1, heap grows on demand |
| Nokia E72 | S60 3rd Edition FP2 (3.2), 031.023 | CLDC 1.1 / MIDP 2.1, heap grows on demand |
| Nokia C7 | Symbian^3 (S60 5.2), 2.003 | CLDC 1.1 / MIDP 2.1, heap grows on demand |

**Parity:** all 80 runs are complete; in each the phone gives the same top-1 class as PyTorch for
every input, and the largest relative difference from the exported model is 7.2e-6 (MobileNet V1,
jar 24; at most 1.1e-6 for the others).

The tables give the **median latency per input in milliseconds**. "Heap used" is the Java heap in
use once the model and inputs are loaded on the Nokia 6600i, which has a fixed 2 MB heap; the S60
phones use about 90 KB more. "Accuracy" is PyTorch's on the whole test split (the phones' outputs
match it). The Pets jars run 1 test photo, the others 20 test inputs, each 5 times.

**A. Image size:** one network (stride-4 first layer, 24,050 parameters) on Oxford-IIIT Pets, cat or
dog, from 96 to 304 pixels. Time and memory grow with the image area; at 304 × 304 the model and
its input take 1,838 KB of the 6600i's 2 MB heap.

| Jar | Input | M MACs | Heap used | Accuracy | Nokia 6600i | Nokia 6210 Navigator | Nokia E72 | Nokia C7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `01_pets_s4_96` | 3×96×96 | 5.8 | 294 KB | 84.2% | 3,942 | 5,448 | 1,650 | 1,263 |
| `02_pets_s4_128` | 3×128×128 | 10.2 | 427 KB | 83.8% | 6,941 | 10,054 | 2,889 | 2,225 |
| `03_pets_s4_192` | 3×192×192 | 23.0 | 807 KB | 82.7% | 15,780 | 26,060 | 6,498 | 5,119 |
| `04_pets_s4_256` | 3×256×256 | 40.9 | 1,339 KB | 81.7% | 28,554 | 41,825 | 11,698 | 9,285 |
| `05_pets_s4_288` | 3×288×288 | 51.8 | 1,662 KB | 79.9% | 36,128 | 57,678 | 14,799 | 11,732 |
| `06_pets_s4_304` | 3×304×304 | 57.7 | 1,838 KB | 80.2% | 40,797 | 61,665 | 16,641 | 13,016 |

**B. Architecture:** five networks on the same task at one size, 88 × 88.

| Jar | Network | Parameters | M MACs | Heap used | Accuracy | Nokia 6600i | Nokia 6210 Navigator | Nokia E72 | Nokia C7 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `22_pets_s4_88` | stride-4 net (as in A) | 24,050 | 4.8 | 266 KB | 84.1% | 3,291 | 4,544 | 1,416 | 1,054 |
| `23_pets_cnn3_88` | three conv blocks (VGG-like) | 25,634 | 21.2 | 757 KB | 88.9% | 15,171 | 21,134 | 5,991 | 4,667 |
| `08_pets_res8_88` | ResNet-8 | 77,186 | 94.5 | 1,807 KB | 90.5% | 65,205 | 96,692 | 27,126 | 21,578 |
| `24_pets_mbv1_88` | MobileNet V1 | 210,850 | 7.0 | 1,093 KB | 77.8% | 5,054 | 7,324 | 2,088 | 1,563 |
| `25_pets_s8_88` | stride-8 first layer | 26,354 | 1.4 | 253 KB | 81.8% | 954 | 1,247 | 476 | 335 |

**C. Tasks and data types:** images, audio features and motion signals; 6 to 100 classes; with and
without convolutions.

| Jar | Task, network | Input | Parameters | M MACs | Accuracy | Nokia 6600i | Nokia 6210 Navigator | Nokia E72 | Nokia C7 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `11_mnist_lenet_28` | MNIST, LeNet | 1×28×28 | 61,706 | 0.42 | 99.1% | 303 | 417 | 121 | 96 |
| `12_kws_dscnn_49x10` | Speech Commands, DS-CNN | 1×49×10 | 22,604 | 2.66 | 94.8% | 1,890 | 2,680 | 743 | 573 |
| `15_cifar_res8_32` | CIFAR-10, ResNet-8 | 3×32×32 | 77,706 | 12.50 | 84.6% | 8,389 | 11,974 | 3,496 | 2,715 |
| `16_c100_res8_32` | CIFAR-100, ResNet-8 | 3×32×32 | 83,556 | 12.51 | 54.6% | 8,450 | 11,980 | 3,491 | 2,719 |
| `17_fmnist_lenet_28` | Fashion-MNIST, LeNet | 1×28×28 | 61,706 | 0.42 | 91.4% | 304 | 416 | 121 | 95 |
| `18_svhn_cnn3_32` | SVHN, 3 conv blocks | 3×32×32 | 33,834 | 2.81 | 93.9% | 1,886 | 2,612 | 758 | 597 |
| `19_gtsrb_cnn3_32` | GTSRB, 3 conv blocks | 3×32×32 | 67,659 | 2.85 | 94.6% | 1,922 | 2,716 | 771 | 598 |
| `20_har_cnn1_1x128` | UCI-HAR, 1-D CNN | 9×1×128 | 24,518 | 1.23 | 93.8% | 890 | 1,248 | 361 | 280 |
| `21_mnist_mlp_28` | MNIST, MLP (no conv) | 1×28×28 | 235,146 | 0.23 | 98.4% | 157 | 238 | 69 | 55 |

Notes:

* Time follows the number of multiply-adds, not the number of parameters: MobileNet V1 has almost 9× the
  parameters of the stride-4 network but takes 1.5× its time, and the MLP (235,146 parameters) is
  the fastest jar.
* Memory follows the activations of the largest layer and the weights (4 bytes per parameter).
* Single measurements more than 20% above their jar's median: 3% on the 6600i, 8% on the 6210
  Navigator (pauses of up to 6× the median), 18% on the E72 (up to 1.7×), 1.5% on the C7. Quote the
  medians.
* The Pets classes are unbalanced (68% dogs); balanced accuracies are in each jar's `train.json`.
