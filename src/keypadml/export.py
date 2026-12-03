"""keypadml.export(): PyTorch model + a small batch of inputs -> a benchmark .jar for Java ME phones."""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import serialize
from ._version import __version__
from .convert import UnsupportedModelError, convert, macs
from .graph import ACT_NAMES
from .jarfile import build_jad, build_jar, midlet_name
from .photo import photo_settings
from .reference import run_graph

# Typical limits of mid-2000s Java ME phones (they vary a lot by model).
JAR_WARN_BYTES = 1024 * 1024
# Warn when the estimate exceeds what a 2 MB Java heap (e.g. Nokia Series 40) leaves for the benchmark;
# the estimate is an upper bound, so this keeps a little room for the results page.
HEAP_WARN_BYTES = 1900 * 1024
# Above twice that, export() refuses (no Java ME phone of that time can run it) unless force=True.
HEAP_REFUSE_BYTES = 2 * HEAP_WARN_BYTES
# The app's own classes and screens, and the one part of a data file that is open while loading.
HEAP_OVERHEAD_BYTES = 64 * 1024
APP_BYTES = 28 * 1024


def results_text_chars(runs: int, outputs: int, max_outputs: int, ops: int) -> tuple[int, int]:
    """Upper bound of the results file's size in characters: (fixed part, part per input). See Bench.java."""
    per_input = 24 + 8 * runs + (3 + 13 * outputs if outputs <= max_outputs else 3 + 20 * min(5, outputs))
    return 1500 + 100 * ops, per_input


# While the results text is made, its characters are in memory about 3 times, at 2 bytes each.
RESULTS_BYTES_PER_CHAR = 6


class ConversionCheckError(Exception):
    """The exported graph does not reproduce the PyTorch model's outputs (a keypadml bug)."""


class ModelTooBigError(Exception):
    """The benchmark would need more than twice the memory an old phone has (export(force=True) builds it anyway)."""


@dataclass
class ExportResult:
    """What export() produced. All paths are inside `out_dir`."""
    out_dir: Path
    jar: Path
    jad: Path
    reference: Path
    info_path: Path
    info: dict = field(repr=False)

    @property
    def warnings(self) -> list:
        return self.info["warnings"]

    def summary(self) -> str:
        i = self.info
        lines = [
            f"keypadml export: {i['name']}  (model id {i['model_id']})",
            f"  jar      {self.jar}  ({i['jar_bytes'] / 1024:.1f} KB)",
            f"  inputs   {i['n_inputs']} x {tuple(i['input_shape'])}  stored as {i['input_dtype']}",
            f"  weights  {i['params']:,} parameters stored as {i['weights']}",
            f"  compute  {i['macs']:,} multiply-adds per input, {len(i['ops'])} operations",
            f"  memory   ~{i['heap_estimate_bytes'] / 1024:.0f} KB of Java heap needed "
            f"(weights {i['params'] * 4 / 1024:.0f} KB + buffers {i['buffer_floats'] * 4 / 1024:.0f} KB"
            f" + inputs {i['inputs_heap_bytes'] / 1024:.0f} KB + results {i['results_heap_bytes'] / 1024:.0f} KB + app)",
            f"  check    exported graph vs PyTorch: max relative difference {i['conversion_rel_diff']:.1e}",
        ]
        if i.get("torch_accuracy") is not None:
            lines.append(f"  accuracy PyTorch top-1 on these inputs: {i['torch_accuracy']:.2%}"
                         + (f" (exported model: {i['export_accuracy']:.2%})" if i["weights"] != "float32" else ""))
        for w in i["warnings"]:
            lines.append(f"  WARNING  {w}")
        lines.append("Copy the .jar (or .jar + .jad) to the phone, run it, then: "
                     f"keypadml report <results file> --ref {self.out_dir}")
        return "\n".join(lines)

    def __str__(self):
        return self.summary()


def _to_numpy(x, what):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, (list, tuple)):
        return np.asarray(x)
    raise TypeError(f"{what} must be a torch.Tensor, numpy array or list")


def export(model: torch.nn.Module, inputs, labels=None, *, out_dir, name: str | None = None,
           runs: int = 5, warmup: int = 1, profile_reps: int = 5, weights: str = "float32",
           input_dtype: str = "uint8", max_outputs: int = 100, embed_reference: str = "auto",
           check_tolerance: float = 1e-3, class_names=None, photo=None, phone_folder: bool = True,
           force: bool = False) -> ExportResult:
    """Exports `model` and a small batch of `inputs` into a benchmark jar for Java ME phones.

    Args:
        model: a torch.nn.Module (or torch.fx.GraphModule) traceable by torch.fx.
        inputs: (N, C, H, W) or (N, features) tensor/array, already preprocessed as the model expects.
        labels: optional (N,) class indices; the phone then reports top-1 accuracy.
        out_dir: folder for the .jar, .jad, reference.npz and export.json.
        name: benchmark name shown on the phone (default: the model's class name).
        runs: timed runs per input. warmup: untimed runs first (on input 0).
        profile_reps: repetitions per layer for the per-layer timing (0 = skip it).
        weights: "float32", or "int8" (4x smaller jar; per-channel weights, still computed in float).
        input_dtype: "uint8" (per-channel 8-bit, 4x smaller) or "float32" (exact).
        max_outputs: outputs up to this size are saved in full, larger ones as top-5.
        embed_reference: put the PC's outputs in the jar so the phone checks its own results
            (shown on the results page). "auto": all outputs if N x classes <= 20000,
            else only the top-1 classes; "full", "top1" or "none".
        check_tolerance: maximum relative difference allowed between the exported graph and PyTorch.
        class_names: optional list with one name per output, shown on the phone's results page
            instead of class numbers (e.g. CIFAR-10's "cat", "dog", ...).
        photo: dict(mean=[...], std=[...]) for image models: after the benchmark, the phone offers
            "Try it" (classify a camera snapshot or a photo from its memory card). Photos become
            inputs as (pixel / 255 - mean) / std per channel, as torchvision's Normalize, after a
            centre crop to the input's shape (keypadml.prepare_photo does exactly the same on
            the PC). Use the mean and std the model was trained with. digits=True, for MNIST-style
            (1, 28, 28) digit models: the phone first finds the handwritten digit in the picture and
            makes it an MNIST digit (white on black, thick strokes, fitted into 20x20 and centred),
            so a model trained on plain MNIST reads photos of digits written on paper.
        phone_folder: save the results file (and Try it logs) in <memory card>/keypadml/<phone model>/,
            the model as the phone names itself (e.g. Nokia6600i-1c), so one card can collect several
            phones' results; False: at the top of the memory card.
        force: build the jar even when the memory estimate is more than twice the limit of old phones
            (about 3.7 MB); without it, export() raises ModelTooBigError and writes no files.
    """
    if embed_reference not in ("auto", "full", "top1", "none"):
        raise ValueError("embed_reference must be 'auto', 'full', 'top1' or 'none'")
    if weights not in ("float32", "int8"):
        raise ValueError("weights must be 'float32' or 'int8'")
    if runs < 1 or warmup < 0 or profile_reps < 0:
        raise ValueError("runs must be >= 1, warmup and profile_reps >= 0")
    x = _to_numpy(inputs, "inputs").astype(np.float32)
    if x.ndim < 2 or x.shape[0] < 1:
        raise ValueError("inputs must have a batch dimension: (N, C, H, W) or (N, features)")
    n = x.shape[0]
    y = None
    if labels is not None:
        y = _to_numpy(labels, "labels").astype(np.int64).reshape(-1)
        if y.shape[0] != n:
            raise ValueError(f"{n} inputs but {y.shape[0]} labels")

    photo = photo_settings(photo, x.shape[1:])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = midlet_name(name or type(model).__name__)

    # Work on a CPU float32 copy in eval mode; the caller's model is untouched.
    m = copy.deepcopy(model).cpu().float().eval()

    # Inputs as the phone will see them (uint8 storage rounds them slightly).
    in_bytes, seen = serialize.inputs_bytes(x, y, input_dtype)

    with torch.no_grad():
        g = convert(m, torch.from_numpy(seen[:1]).float())
        torch_out = m(torch.from_numpy(seen).float()).reshape(n, -1).double().numpy()

    out_size = int(g.values[g.output].size)
    if class_names is not None:
        class_names = [str(c) for c in class_names]
        if len(class_names) != out_size:
            raise ValueError(f"class_names has {len(class_names)} names, the model has {out_size} outputs")

    # Self-check: the graph (before any int8 rounding) must reproduce PyTorch.
    ir_out = run_graph(g, seen)
    scale = max(float(np.abs(torch_out).max()), 1e-6)
    rel = float(np.abs(ir_out - torch_out).max() / scale)
    if not np.isfinite(rel) or rel > check_tolerance:
        raise ConversionCheckError(
            f"the exported graph differs from PyTorch by {rel:.2e} (relative), more than {check_tolerance}. "
            "Please report this model to keypadml.")

    if weights == "int8":
        serialize.apply_int8(g)
        ir_out = run_graph(g, seen)

    model_bin, plan = serialize.model_bytes(g)
    model_id = hashlib.sha256(model_bin + in_bytes).hexdigest()[:12]
    k = ir_out.shape[1]
    mode = embed_reference if embed_reference != "auto" else ("full" if n * k <= 20000 else "top1")
    data = {"model.bin": model_bin, "inputs.bin": in_bytes}
    if mode != "none":
        data["ref.bin"] = serialize.reference_bytes(ir_out, full=(mode == "full"))
    parts = {name_: serialize.split_parts(name_, content) for name_, content in data.items()}
    cfg = serialize.config_text({
        "name": name, "model_id": model_id, "runs": runs, "warmup": warmup,
        "profile_reps": profile_reps, "max_outputs": max_outputs,
        "input_shape": ",".join(str(int(d)) for d in x.shape[1:]),
        "model_parts": len(parts["model.bin"]), "inputs_parts": len(parts["inputs.bin"]),
        "ref_parts": len(parts.get("ref.bin", ())), "phone_folder": int(bool(phone_folder)),
        # float32 values written exactly, so the phone parses the same numbers prepare_photo uses
        **({"photo_mean": ",".join(repr(float(np.float32(v))) for v in photo["mean"]),
            "photo_std": ",".join(repr(float(np.float32(v))) for v in photo["std"]),
            **({"photo_digits": 1} if photo["digits"] else {})} if photo else {}),
    })

    def acc(out):
        if y is None:
            return None
        return float((out.argmax(1) == y).mean())

    ops = []
    for k, op in enumerate(g.compute_ops()):
        ops.append({
            "index": k, "name": op.name, "kind": op.kind,
            "activation": ACT_NAMES.get(op.act[0], str(op.act[0])),
            "output_shape": list(g.values[op.output].shape),
            "params": op.params(), "macs": macs(g, op),
        })
    params = g.param_count()
    per_input = int(np.prod(x.shape[1:])) * (1 if input_dtype == "uint8" else 4)
    inputs_heap = n * per_input
    ref_per_input = {"full": 4 * (out_size + 1), "top1": 4, "none": 0}[mode]
    # Two peaks: while loading (the app and one part of a data file on top of the model and inputs), and at
    # the end, when the results text is made. The larger fixed part is used, and the results text of every
    # input is always counted, so this is an upper estimate.
    chars_fixed, chars_per_input = results_text_chars(runs, out_size, max_outputs, len(ops))
    overhead = max(HEAP_OVERHEAD_BYTES, APP_BYTES + RESULTS_BYTES_PER_CHAR * chars_fixed)
    results_per_input = RESULTS_BYTES_PER_CHAR * chars_per_input + 8 * runs + 100      # + the times and answers
    fixed_heap = params * 4 + plan["buffer_floats"] * 4 + overhead
    heap_per_input = per_input + ref_per_input + results_per_input
    heap = fixed_heap + n * heap_per_input
    heap_msg = None
    if heap > HEAP_WARN_BYTES:
        msg = (f"the benchmark needs ~{heap / 1024:.0f} KB of Java heap (weights {params * 4 / 1024:.0f} KB, "
               f"activations {plan['buffer_floats'] * 4 / 1024:.0f} KB, inputs {inputs_heap / 1024:.0f} KB, results {n * results_per_input / 1024:.0f} KB); "
               f"old phones often have 1-2 MB, about {HEAP_WARN_BYTES // 1024} KB of it usable")
        fit = (HEAP_WARN_BYTES - fixed_heap) // heap_per_input
        if fit >= 1 and fit < n:
            msg += (f". With big inputs, embed fewer: about {fit} input{'s' if fit > 1 else ''} fit "
                    f"(each takes {heap_per_input / 1024:.0f} KB), e.g. inputs[:{fit}]")
        elif fit < 1 and params >= plan["buffer_floats"]:
            msg += (". Even one input does not fit, and the memory is mostly the weights: use a model with fewer "
                    "parameters (int8 weights make the jar smaller, not the memory)")
        elif fit < 1:
            msg += (". Even one input does not fit: make the input smaller, or shrink it early in the model "
                    "(e.g. a stride-2 first layer or fewer channels in it), which makes the activations smaller")
        heap_msg = msg
    if heap > HEAP_REFUSE_BYTES and not force:
        raise ModelTooBigError(
            f"{heap_msg}. Not exported: that is more than twice the {HEAP_WARN_BYTES // 1024} KB limit, so no "
            "old phone can run it. export(..., force=True) builds the jar anyway.")

    jar = out_dir / f"{name.replace(' ', '_')}.jar"
    jad = jar.with_suffix(".jad")
    files = {"bench.cfg": cfg.encode()}
    for content in parts.values():
        files.update(content)
    if class_names is not None:
        files["classes.bin"] = serialize.class_names_bytes(class_names)
    jar_size = build_jar(jar, name, files)
    build_jad(jad, name, jar.name, jar_size)

    warn = []
    if jar_size > JAR_WARN_BYTES:
        warn.append(f"the jar is {jar_size / 1024:.0f} KB; the limit depends on the phone (a Nokia 6600i installs "
                    "4 MB, some older phones refuse jars over 1 MB or less): try it, or make the jar smaller "
                    "with weights='int8' or fewer inputs")
    if heap_msg:
        warn.append(heap_msg)
    for w in warn:
        warnings.warn(w, stacklevel=2)

    info = {
        "keypadml_version": __version__, "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "name": name, "model_id": model_id, "model_class": type(model).__name__,
        "n_inputs": n, "input_shape": list(x.shape[1:]), "input_dtype": input_dtype, "weights": weights,
        "runs": runs, "warmup": warmup, "profile_reps": profile_reps, "max_outputs": max_outputs,
        "params": params, "macs": int(sum(o["macs"] for o in ops)), "ops": ops,
        "slots": plan["slots"], "buffer_floats": plan["buffer_floats"],
        "inputs_heap_bytes": inputs_heap, "reference_heap_bytes": n * ref_per_input,
        "results_heap_bytes": n * results_per_input, "heap_per_input_bytes": heap_per_input,
        "heap_estimate_bytes": heap, "jar_bytes": jar_size,
        "output_size": out_size, "class_names": class_names, "photo": photo,
        "conversion_rel_diff": rel,
        "torch_accuracy": acc(torch_out),
        "export_accuracy": acc(ir_out),
        "warnings": warn, "embedded_reference": mode,
        "jar": jar.name, "jad": jad.name,
    }
    ref = out_dir / "reference.npz"
    np.savez_compressed(ref, inputs=seen, labels=(y if y is not None else np.full(n, -1)),
                        torch_outputs=torch_out.astype(np.float32), export_outputs=ir_out,
                        model_id=np.array(model_id))
    info_path = out_dir / "export.json"
    info_path.write_text(json.dumps(info, indent=2))
    return ExportResult(out_dir, jar, jad, ref, info_path, info)


def sample(dataset, n: int = 50, seed: int = 0):
    """Picks n random (input, label) items from a map-style dataset; returns (inputs, labels) tensors."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(dataset), generator=g)[:n].tolist()
    xs, ys = zip(*(dataset[i] for i in idx))
    return torch.stack([torch.as_tensor(v) for v in xs]), torch.as_tensor(ys)


__all__ = ["export", "sample", "ExportResult", "UnsupportedModelError", "ConversionCheckError", "ModelTooBigError"]
