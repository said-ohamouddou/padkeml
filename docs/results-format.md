# Results file format

## Version 2: JSON (retrobench 0.3+)

The phone saves `rb_<name>_<number>.json`, written by `Bench.run()` in
`java/phone/rb/Bench.java` and read by `retrobench/report.py`. It is plain ASCII: other
characters in names are written as `\uXXXX`. Values that are unknown are `null`
(e.g. `java_vm` on a phone, or `ref_agree` when the jar has no `ref.bin`), and so are
NaN or infinite outputs, which JSON does not allow.

```json
{
"format": "retrobench-results",
"version": 2,
"name": "LeNet",
"model_id": "554f28fb7a9d",
"platform": "Nokia6600i-1c/36.16",
"configuration": "CLDC-1.1",
"profiles": "MIDP-2.1",
"java_vm": null,
"heap_total": 2097152,
"heap_free_start": 1748172,
"heap_free_loaded": 1724144,
"heap_free_end": 1687356,
"heap_total_loaded": 2097152,
"heap_model_bytes": 24028,
"heap_model_min_bytes": 348744,
"params": 61706,
"load_ms": 130,
"first_run_ms": 344,
"n_inputs": 100,
"runs": 5,
"warmup": 2,
"profile_reps": 5,
"output_size": 10,
"input_shape": [1, 28, 28],
"batch_size": 1,
"outputs": "full",
"ref_agree": 100,
"ref_max_rel_diff": 2.3355449E-7,
"timing": "isolated",
"loader": "parts",
"screen_updates": 37,
"labels": [7, 2, ...],
"preds": [7, 2, ...],
"times_ms": [
[320,317,317,317,317],
...
],
"output_values": [
[-1.2,0.3,...],
...
],
"layers": [
{"index":0,"name":"conv1","kind":"conv","ms_total":461,"reps":5},
...
],
"complete": true
}
```

| Key | Meaning |
|---|---|
| `format`, `version` | always `"retrobench-results"` and `2` |
| `name`, `model_id` | benchmark name; 12 hex digits that must match the export's `reference.npz` |
| `platform`, `configuration`, `profiles`, `java_vm` | `microedition.platform`, `.configuration`, `.profiles`, `java.vm.name` |
| `heap_total`, `heap_total_loaded` | `Runtime.totalMemory()` at the start and after loading the model and inputs (bytes) |
| `heap_free_start`, `heap_free_loaded`, `heap_free_end` | `Runtime.freeMemory()` before loading, after loading, at the end |
| `heap_model_bytes` | used heap after loading − used heap before: the model + inputs |
| `heap_model_min_bytes` | the least the model + inputs can take (4 × (weights + buffer floats) + inputs). `heap_model_bytes` below this is not the model's size: on phones that hold opened files in the heap (Nokia 6600i), jars without `loader: parts` opened the data files before the first reading, and their freed copies hid the model's growth. `heap_total_loaded` − `heap_free_loaded` is still the whole heap in use |
| `params`, `output_size` | number of weights; values per output |
| `input_shape`, `batch_size` | one input's shape without the batch dimension (from `bench.cfg`; `[]` if the jar did not say), and inputs per inference: always `1`, the phone runs one input at a time |
| `load_ms`, `first_run_ms` | time to read `model.bin` (with `loader: parts` this includes opening it); the very first inference |
| `n_inputs`, `runs`, `warmup`, `profile_reps` | the workload |
| `outputs` | `"full"`: `output_values` has every output value; `"top5"` (outputs larger than `max_outputs`): `output_top5` has `[class, value]` pairs, best first |
| `ref_agree` | inputs whose top-1 matches the PC's (`null` without `ref.bin`) |
| `ref_max_rel_diff` | max \|phone − PC\| / max \|PC\|, checked on the phone (`null` unless `ref.bin` holds all outputs) |
| `timing`, `screen_updates` | `"isolated"`: no screen redraw during timed runs (see below); how many progress updates there were |
| `loader` | `"parts"`: the data files are stored in parts, opened one at a time. Missing in older files, whose jars opened whole files before timing the load |
| `labels`, `preds` | per input: the label (`-1` = none) and the phone's top-1 class |
| `times_ms` | per input, one time per run (integer ms from `System.currentTimeMillis()`) |
| `layers` | per operation: total ms over `reps` repetitions on input 0 (empty when `profile_reps` is 0) |
| `complete` | always `true`, written last: a file that does not end with it was cut off |

Outputs are from the first timed run of each input.

**Timing protocol (0.2+):** inputs are timed in passes (`runs` passes over all N inputs). The
progress screen is updated only between two timed runs, at the start of each pass and then at
most every 5 s. After each update the benchmark waits until the phone has redrawn the screen,
calls `System.gc()`, and only then times the next input. Jars from 0.1 redrew the screen during
timed runs, which inflated some times (use the median for those files).

## Version 1: plain text (retrobench 0.1–0.2)

Jars from retrobench 0.1 and 0.2 saved a plain-text file `rb_<name>_<number>.txt`. `retrobench report` still reads it.

```
retrobench-results 1
name=<benchmark name>
model_id=<12 hex digits; must match the export's reference.npz>
platform=<microedition.platform>
configuration=<microedition.configuration>
profiles=<microedition.profiles>
java_vm=<java.vm.name, desktop only>
heap_total=<bytes>              Runtime.totalMemory() at start
heap_free_start=<bytes>         free heap before loading
heap_free_loaded=<bytes>        free heap after loading model + inputs
heap_free_end=<bytes>
heap_total_loaded=<bytes>       Runtime.totalMemory() after loading
heap_model_bytes=<bytes>        used heap after loading - used heap before (model + inputs)
heap_model_min_bytes=<bytes>    the least the model + inputs can take (4 x (weights + buffer floats) + inputs);
                                heap_model_bytes below this means the phone's heap figures are unusable (0.2+)
params=<number of weights>
load_ms=<time to read model.bin>
first_run_ms=<the very first inference>
n_inputs=<N>  runs=<R>  warmup=<W>  profile_reps=<P>   (one per line)
output_size=<K>
outputs=full|top5|none          none: rebuilt from 0.2 QR codes (no output values)
ref_agree=<inputs whose top-1 matches the PC's>          (empty if no ref.bin)
ref_max_rel_diff=<max |phone - PC| / max |PC| on the phone>  (empty unless full ref.bin)
timing=isolated                 0.2+: no screen redraw during timed runs (see below)
screen_updates=<count>          0.2+: progress updates, all outside the timed runs
source=qr                       only in files rebuilt from 0.2 QR codes
[runs]
<i>,<label or -1>,<predicted class>,<ms run 1> <ms run 2> ... <ms run R>
[outputs]
<i>,<v0> <v1> ... <vK-1>                 when outputs=full
<i>,<class>:<value> ... (5 pairs)         when outputs=top5
[layers]
<op index>,<name>,<kind>,<total ms for P repetitions>,<P>
[end]
```

Outputs are from the first timed run of each input. Times are integer milliseconds from
`System.currentTimeMillis()`. A file without `[end]` is incomplete. The timing protocol is the
one described above.
