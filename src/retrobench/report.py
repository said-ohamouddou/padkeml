"""Reads a phone's results file and turns it into accuracy, latency and parity numbers.

Phones with retrobench 0.3+ jars save JSON (rb_<name>_<n>.json, version 2). Older jars saved a
plain-text file (rb_<name>_<n>.txt, version 1); both are read. Formats: docs/results-format.md.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PARITY_TOLERANCE = 1e-3   # max |phone - reference| / max |reference|


class ResultsFormatError(Exception):
    pass


# Student's t (97.5%) for 1..30 degrees of freedom; 1.96 beyond.
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def _ci95(times) -> float:
    """Half-width of the 95% confidence interval of the mean, from every timed run (pauses included).

    It treats the runs as independent, and covers this one benchmark run only: repeating the benchmark
    can shift the result by more (about 1% on a Nokia 6600i).
    """
    n = len(times)
    if n < 2:
        return 0.0
    t = _T975[n - 2] if n - 1 <= len(_T975) else 1.96
    return float(t * times.std(ddof=1) / math.sqrt(n))



@dataclass
class Report:
    meta: dict
    labels: np.ndarray            # (N,) -1 = unlabelled
    preds: np.ndarray             # (N,) phone's top-1
    times_ms: np.ndarray          # (N, runs)
    outputs: np.ndarray | None    # (N, K) when saved in full
    top5: list | None             # per input [(index, value), ...] when the output was large
    layers: list = field(default_factory=list)
    reference: dict | None = None
    export_info: dict | None = None
    notes: list = field(default_factory=list)

    # ---------------------------------------------------------------- loading
    @classmethod
    def load(cls, results_path, ref=None) -> "Report":
        """results_path: the file saved by the phone. ref: the export folder (or its reference.npz)."""
        text = Path(results_path).read_text(encoding="utf-8", errors="replace")
        rep = cls._parse(text)
        if ref is not None:
            rep._attach(Path(ref))
        return rep

    @classmethod
    def _parse(cls, text: str) -> "Report":
        if text.lstrip().startswith("{"):
            return cls._parse_json(text)
        return cls._parse_text(text)

    @classmethod
    def _parse_json(cls, text: str) -> "Report":
        try:
            d = json.loads(text)
        except ValueError as e:
            raise ResultsFormatError(f"results file is truncated or damaged (not valid JSON: {e})") from None
        if not isinstance(d, dict) or d.get("format") != "retrobench-results":
            raise ResultsFormatError("not a retrobench results file (no \"format\": \"retrobench-results\")")
        if d.get("version") != 2:
            raise ResultsFormatError(f"unsupported results version {d.get('version')!r} (this retrobench reads 2)")
        if d.get("complete") is not True:
            raise ResultsFormatError("results file is truncated (no \"complete\": true)")
        try:
            # The same flat settings as the older text format, as strings; null means not known.
            meta = {k: str(v) for k, v in d.items() if v is not None and not isinstance(v, (list, dict, bool))}
            if d.get("input_shape"):
                meta["input_shape"] = "x".join(str(int(v)) for v in d["input_shape"])
            labels = np.array(d["labels"], dtype=int)
            preds = np.array(d["preds"], dtype=int)
            times = np.array(d["times_ms"], dtype=float)
            outputs = top5 = None
            if d.get("outputs") == "full":
                outputs = np.array([[np.nan if v is None else v for v in row] for row in d["output_values"]],
                                   dtype=float)
            elif d.get("outputs") == "top5":
                top5 = [[(int(c), float("nan") if v is None else float(v)) for c, v in row]
                        for row in d["output_top5"]]
            layers = [{"index": int(l["index"]), "name": l["name"], "kind": l["kind"],
                       "ms_total": int(l["ms_total"]), "reps": int(l["reps"]),
                       "ms_per_run": int(l["ms_total"]) / max(1, int(l["reps"]))} for l in d.get("layers", [])]
        except (KeyError, TypeError, ValueError) as e:
            raise ResultsFormatError(f"results file is missing or has a bad field: {e}") from None
        if not (len(labels) == len(preds) == len(times)):
            raise ResultsFormatError("results file: labels, preds and times_ms have different lengths")
        return cls(meta, labels, preds, times, outputs, top5, layers)

    @classmethod
    def _parse_text(cls, text: str) -> "Report":
        """The plain-text results file of retrobench 0.1 and 0.2 jars (version 1)."""
        lines = text.replace("\r", "").split("\n")
        if not lines or lines[0].strip() != "retrobench-results 1":
            raise ResultsFormatError("not a retrobench results file (missing 'retrobench-results 1' header)")
        meta, section = {}, None
        rows = {"runs": [], "outputs": [], "layers": []}
        ended = False
        for line in lines[1:]:
            line = line.strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1]
                if section == "end":
                    ended = True
                    break
                continue
            if section is None:
                k, _, v = line.partition("=")
                meta[k] = v
            elif section in rows:
                rows[section].append(line)
        if not ended:
            raise ResultsFormatError("results file is truncated (no [end] marker)")

        labels, preds, times = [], [], []
        for r in rows["runs"]:
            i, lab, pred, ts = r.split(",", 3)
            labels.append(int(lab))
            preds.append(int(pred))
            times.append([int(t) for t in ts.split()])
        outputs, top5 = None, None
        if meta.get("outputs") == "full":
            outputs = np.array([[float(v) for v in r.split(",", 1)[1].split()] for r in rows["outputs"]])
        elif meta.get("outputs") == "top5":
            top5 = [[(int(p.split(":")[0]), float(p.split(":")[1])) for p in r.split(",", 1)[1].split()]
                    for r in rows["outputs"]]
        layers = []
        for r in rows["layers"]:
            k, name, kind, ms, reps = r.split(",")
            layers.append({"index": int(k), "name": name, "kind": kind, "ms_total": int(ms), "reps": int(reps),
                           "ms_per_run": int(ms) / max(1, int(reps))})
        return cls(meta, np.array(labels), np.array(preds), np.array(times, dtype=float), outputs, top5, layers)

    def _attach(self, ref: Path):
        npz = ref / "reference.npz" if ref.is_dir() else ref
        info = npz.parent / "export.json"
        data = np.load(npz)
        self.reference = {k: data[k] for k in data.files}
        if info.exists():
            self.export_info = json.loads(info.read_text())
        ref_id = str(self.reference.get("model_id", ""))
        if ref_id and self.meta.get("model_id") and ref_id != self.meta["model_id"]:
            self.notes.append(f"model id {self.meta['model_id']} does not match the reference ({ref_id}): "
                              "these results come from a different export; parity not checked")
            self.reference = None

    # ---------------------------------------------------------------- numbers
    @property
    def n(self) -> int:
        return len(self.preds)

    def input_shape(self) -> str | None:
        """One input's shape, e.g. "3x32x32": from the results file (0.3+) or the export."""
        if self.meta.get("input_shape"):
            return self.meta["input_shape"]
        shape = (self.export_info or {}).get("input_shape")
        return "x".join(str(int(v)) for v in shape) if shape else None

    @property
    def batch_size(self) -> int:
        """Inputs per inference: always 1 (the phone runs one input at a time)."""
        return int(self.meta.get("batch_size", 1))

    def accuracy(self) -> float | None:
        m = self.labels >= 0
        return float((self.preds[m] == self.labels[m]).mean()) if m.any() else None

    def top5_accuracy(self) -> float | None:
        m = self.labels >= 0
        if not m.any() or (self.outputs is None and self.top5 is None):
            return None                     # no labels, or no output values saved
        if self.outputs is not None:
            k = min(5, self.outputs.shape[1])
            top = np.argsort(-self.outputs, axis=1)[:, :k]
        else:
            top = np.array([[i for i, _ in row] for row in self.top5])
        hit = np.array([self.labels[i] in top[i] for i in range(self.n)])
        return float(hit[m].mean())

    def latency(self, skip_passes: int = 0) -> dict:
        """Timing statistics. skip_passes: leave out the first timed passes over the inputs."""
        t = self.times_ms[:, skip_passes:]
        per_input = np.median(t, axis=1)
        flat = t.reshape(-1).astype(float)
        mean = float(flat.mean())
        return {
            "mean_ms": mean,
            "median_ms": float(np.median(per_input)),
            "std_ms": float(flat.std(ddof=1)) if flat.size > 1 else 0.0,
            "min_ms": float(flat.min()),
            "max_ms": float(flat.max()),
            "p90_ms": float(np.percentile(flat, 90)),
            "ci95_mean_ms": _ci95(flat),
            "throughput_per_s": 1000.0 / mean if mean > 0 else float("inf"),
            "first_run_ms": float(self.meta.get("first_run_ms", "nan")),
            "load_ms": float(self.meta.get("load_ms", "nan")),
            "measurements": int(flat.size),
        }

    def memory(self) -> dict:
        def num(k):
            try:
                return int(self.meta[k])
            except (KeyError, ValueError):
                return None
        total, start, loaded = num("heap_total"), num("heap_free_start"), num("heap_free_loaded")
        model = num("heap_model_bytes")
        if model is None and start is not None and loaded is not None:
            model = start - loaded
        info = self.export_info or {}
        # The least the model + inputs can take: the phone stores weights (and activations) as floats.
        minimum = num("heap_model_min_bytes")
        if minimum is None and num("params") is not None:
            minimum = 4 * num("params") + 4 * int(info.get("buffer_floats", 0)) + int(info.get("inputs_heap_bytes", 0))
        measured_ok = model is not None and (minimum is None or model >= minimum)
        # All the heap in use once the model and inputs are loaded (app included). Older jars opened
        # their data files before the first reading; on phones that hold opened files in the heap the freed
        # copies then hide the model's growth, but not this figure.
        total_loaded = num("heap_total_loaded") or total
        used = total_loaded - loaded if total_loaded is not None and loaded is not None else None
        return {"heap_total_bytes": total_loaded,
                "heap_used_bytes": used,
                "heap_used_plausible": used is not None and (minimum is None or used >= minimum),
                "model_and_inputs_bytes": model,
                "model_and_inputs_min_bytes": minimum,
                "model_and_inputs_estimate_bytes": info.get("heap_estimate_bytes"),
                "measured": measured_ok}

    def _phone_parity(self) -> dict | None:
        """The check the phone did itself against the reference embedded in the jar."""
        agree = self.meta.get("ref_agree", "")
        if agree == "":
            return None
        rel = self.meta.get("ref_max_rel_diff", "")
        res = {"agree_with_export": int(agree) / max(1, self.n),
               "max_rel_diff": float(rel) if rel not in ("", "NaN") else None,
               "compared": "on the phone (reference embedded in the jar)"}
        res["ok"] = (res["max_rel_diff"] <= PARITY_TOLERANCE) if res["max_rel_diff"] is not None \
            else res["agree_with_export"] == 1.0
        return res

    def parity(self) -> dict | None:
        """How closely the phone's outputs match the exported model run in float64 on the PC."""
        if self.outputs is None and self.top5 is None:      # no output values (files rebuilt from 0.2 QR codes)
            res = self._phone_parity()
            if res is not None and self.reference is not None:
                res["agree_with_pytorch"] = float((self.preds == self.reference["torch_outputs"].argmax(1)).mean())
            return res
        if self.reference is None:
            return self._phone_parity()
        ref = self.reference["export_outputs"]
        torch_out = self.reference["torch_outputs"]
        if ref.shape[0] != self.n:
            return {"ok": False, "error": f"reference has {ref.shape[0]} inputs, results have {self.n}"}
        res = {"agree_with_export": float((self.preds == ref.argmax(1)).mean()),
               "agree_with_pytorch": float((self.preds == torch_out.argmax(1)).mean())}
        scale = max(float(np.abs(ref).max()), 1e-12)
        if self.outputs is not None:
            diff = np.abs(self.outputs - ref)
        else:
            diff = np.array([abs(v - ref[i, j]) for i, row in enumerate(self.top5) for j, v in row])
        res["max_abs_diff"] = float(diff.max())
        res["max_rel_diff"] = float(diff.max() / scale)
        res["compared"] = "all outputs" if self.outputs is not None else "top-5 outputs"
        res["compared"] += ", checked on the PC"
        res["ok"] = bool(res["max_rel_diff"] <= PARITY_TOLERANCE)
        return res

    def layer_table(self) -> list:
        """Per-layer time, share of the total and (if export.json is known) MACs per ms."""
        total = sum(l["ms_per_run"] for l in self.layers) or 1.0
        ops = {o["index"]: o for o in (self.export_info or {}).get("ops", [])}
        out = []
        for l in self.layers:
            row = dict(l)
            row["share"] = l["ms_per_run"] / total
            o = ops.get(l["index"])
            if o and not row["name"]:                 # files rebuilt from 0.2 QR codes carry no names
                row["name"], row["kind"] = o["name"], o["kind"]
            if o:
                row["macs"] = o["macs"]
                row["params"] = o["params"]
                row["output_shape"] = o["output_shape"]
                row["mmacs_per_s"] = (o["macs"] / 1e6) / (l["ms_per_run"] / 1000) if l["ms_per_run"] > 0 else None
            out.append(row)
        return out

    # ---------------------------------------------------------------- output
    def to_dict(self) -> dict:
        return {
            "device": {k: self.meta.get(k) for k in ("platform", "configuration", "profiles", "java_vm")},
            "benchmark": {**{k: self.meta.get(k) for k in ("name", "model_id", "n_inputs", "runs", "warmup",
                                                            "profile_reps", "params")},
                          "input_shape": self.input_shape(), "batch_size": self.batch_size},
            "accuracy_top1": self.accuracy(),
            "accuracy_top5": self.top5_accuracy(),
            "reference_accuracy_top1": (self.export_info or {}).get("torch_accuracy"),
            "latency": self.latency(),
            "latency_steady_state": self.steady_state(),
            "memory": self.memory(),
            "parity": self.parity(),
            "layers": self.layer_table(),
            "notes": self.notes + self._timing_notes(),
        }

    def to_json(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    def layers_csv(self, path):
        rows = self.layer_table()
        keys = ["index", "name", "kind", "ms_per_run", "share", "macs", "params", "mmacs_per_s", "reps"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    def steady_state(self) -> dict | None:
        """Latency without the first timed pass over the inputs (None with only one pass).

        The first pass is where start-up effects show (on a Nokia 6600i: a few 600-750 ms pauses in
        the first ~40 s), and it also does extra work between timings (recording the outputs).
        """
        runs = self.times_ms.shape[1]
        if runs < 2:
            return None
        res = self.latency(skip_passes=1)
        res["passes"] = f"2-{runs}" if runs > 2 else "2"
        return res

    def _timing_notes(self) -> list:
        notes = []
        if self.meta.get("timing") != "isolated" and self.meta.get("platform", "").find("desktop") < 0:
            notes.append("made by a jar from retrobench 0.1, which redrew the progress screen during timed runs: "
                         "some times include redraw delays, so quote the median, not the mean (re-export with "
                         "retrobench 0.2 for clean timings)")
        mem = self.memory()
        if not mem["measured"] and not mem["heap_used_plausible"] and mem["model_and_inputs_bytes"] is not None:
            notes.append("this device's heap figures (Runtime.freeMemory/totalMemory) can't account for the model, "
                         "so its memory use was not measured; the memory line shows the least it needs and the "
                         "export's estimate instead")
        lat = self.latency()
        if lat["median_ms"] < 20:
            notes.append("median under 20 ms: phone clocks often tick in 1-16 ms steps, so use more runs "
                         "(runs=...) or a bigger model for precise numbers")
        return notes

    def __str__(self) -> str:
        m = self.meta
        lat = self.latency()
        mem = self.memory()
        out = [f"retrobench report: {m.get('name')} (model id {m.get('model_id')})",
               f"  device     {m.get('platform') or '?'}"
               + (f"  [{m.get('configuration')}, {m.get('profiles')}]" if m.get("configuration") else ""),
               f"  workload   {self.n} inputs x {m.get('runs')} runs (+{m.get('warmup')} warm-up), "
               + (f"input {self.input_shape()}, " if self.input_shape() else "")
               + f"batch {self.batch_size}, {int(m.get('params', 0)):,} parameters"]
        acc, acc5 = self.accuracy(), self.top5_accuracy()
        if acc is not None:
            line = f"  accuracy   top-1 {acc:.2%}"
            if acc5 is not None and (self.outputs is None or self.outputs.shape[1] > 5):  # top-5 meaningful
                line += f", top-5 {acc5:.2%}"
            ref_acc = (self.export_info or {}).get("torch_accuracy")
            if ref_acc is not None:
                line += f"   (PyTorch on the PC: {ref_acc:.2%})"
            out.append(line)
        out.append(f"  latency    median {lat['median_ms']:.1f} ms, mean {lat['mean_ms']:.1f} "
                   f"± {lat['ci95_mean_ms']:.1f} ms (95% CI), min {lat['min_ms']:.0f}, p90 {lat['p90_ms']:.0f}, "
                   f"max {lat['max_ms']:.0f} ms")
        out.append(f"             first run {lat['first_run_ms']:.0f} ms, model load {lat['load_ms']:.0f} ms, "
                   f"{lat['throughput_per_s']:.2f} inputs/s")
        st = self.steady_state()
        if st is not None:
            out.append(f"  steady     passes {st['passes']} of {self.times_ms.shape[1]} (pass 1 left out): "
                       f"median {st['median_ms']:.1f} ms, mean {st['mean_ms']:.1f} ± {st['ci95_mean_ms']:.1f} ms, "
                       f"min {st['min_ms']:.0f}, p90 {st['p90_ms']:.0f}, max {st['max_ms']:.0f} ms")
        if mem["heap_total_bytes"]:
            used = mem["model_and_inputs_bytes"]
            line = f"  memory     heap {mem['heap_total_bytes'] / 1024:.0f} KB"
            if mem["measured"] and used is not None:
                line += f", model + inputs {used / 1024:.0f} KB"
            elif mem["heap_used_plausible"]:
                line += (f", {mem['heap_used_bytes'] / 1024:.0f} KB in use after loading "
                         f"(model + inputs: at least {mem['model_and_inputs_min_bytes'] / 1024:.0f} KB; the rest is the app)")
            elif used is not None:
                line += (f", model + inputs NOT MEASURABLE: the phone reported {used / 1024:.0f} KB, but they "
                         f"need at least {mem['model_and_inputs_min_bytes'] / 1024:.0f} KB")
                if mem["model_and_inputs_estimate_bytes"]:
                    line += f" (estimate from the export: {mem['model_and_inputs_estimate_bytes'] / 1024:.0f} KB)"
            out.append(line)
        p = self.parity()
        if p is not None:
            if "error" in p:
                out.append(f"  parity     {p['error']}")
            else:
                rel = f"max relative difference {p['max_rel_diff']:.1e}, " if p.get("max_rel_diff") is not None else ""
                torch_part = f", as PyTorch {p['agree_with_pytorch']:.0%}" if "agree_with_pytorch" in p else ""
                out.append(f"  parity     {'OK' if p['ok'] else 'MISMATCH'}: {rel}same top-1 as the exported "
                           f"model {p['agree_with_export']:.0%}{torch_part} ({p['compared']})")
        layers = self.layer_table()
        if layers:
            out.append("  slowest layers (ms per run):")
            for r in sorted(layers, key=lambda r: -r["ms_per_run"])[:8]:
                extra = f"  {r['mmacs_per_s']:.2f} MMAC/s" if r.get("mmacs_per_s") else ""
                out.append(f"    {r['ms_per_run']:9.2f}  {r['share']:6.1%}  {r['kind']:<12} {r['name']}{extra}")
        for note in self.notes + self._timing_notes():
            out.append(f"  note       {note}")
        return "\n".join(out)


def report(results_path, ref=None) -> Report:
    """Reads a results file saved by the phone. ref: the export folder, for parity and layer MACs."""
    return Report.load(results_path, ref)
