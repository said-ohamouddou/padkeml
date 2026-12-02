"""Binary files read by the phone runtime (java/phone/rb): model.bin, inputs.bin, bench.cfg.

The jar stores model.bin, inputs.bin and ref.bin cut into parts of PART_BYTES (model.bin.0,
model.bin.1, ...), read one at a time by java/phone/kp/Parts.java: some phones hold an opened jar
file whole in the Java heap, next to the arrays read from it.

All numbers are big-endian (Java's DataInputStream).

model.bin (version 1)
    int magic "RBM1", int version
    int nSlots, int slotSize[nSlots]            buffers, in floats
    int inputSlot, inputSize, outputSlot, outputSize
    int nOps, then per op:
        int code, UTF name, ints inputSlots, int outputSlot, ints params, floats fparams,
        int nTensors, tensors
    ints   = int n, int[n];  floats = int n, float[n]
    tensor = byte dtype (0 float32 | 1 int8), int length,
             float32: float[length]
             int8:    int channels, float scale[channels], byte[length]   (value = q * scale[channel])

ref.bin (optional): int magic "RBR1", int n, int k, byte full, int top1[n], [float outputs[n*k]]

classes.bin (optional): int count, then count names as Java modified-UTF-8 strings (DataInputStream.readUTF)

bench.cfg: key=value lines (name, model_id, runs, warmup, profile_reps, max_outputs, input_shape=C,H,W,
    model_parts, inputs_parts, ref_parts, phone_folder (1 or 0), and for "Try it" photo_mean and photo_std:
    comma-separated floats)

inputs.bin (version 1)
    int magic "RBI1", int version, int count, int size, int channels, byte dtype (0 float32 | 1 uint8)
    uint8: float scale[channels], float offset[channels], byte[count*size]  (value = q * scale + offset)
    float32: float[count*size]
    int label[count]   (-1 = none)
"""

from __future__ import annotations

import struct

import numpy as np

from .graph import Graph

MODEL_MAGIC = 0x52424D31
INPUTS_MAGIC = 0x52424931
REF_MAGIC = 0x52425231
VERSION = 1
PART_BYTES = 32 * 1024

OP_CODES = {"conv": 1, "linear": 2, "affine": 3, "act": 4, "maxpool": 5, "avgpool": 6,
            "adaptive_avg": 7, "adaptive_max": 8, "add": 9, "mul": 10, "concat": 11,
            "softmax": 12, "log_softmax": 13, "scalar": 14}


def split_parts(name: str, data: bytes) -> dict:
    """{"model.bin.0": first PART_BYTES bytes, "model.bin.1": ...}."""
    return {f"{name}.{i}": data[o:o + PART_BYTES] for i, o in enumerate(range(0, len(data), PART_BYTES))}


def quantize_int8(w: np.ndarray):
    """Symmetric per-output-channel int8. Returns (q int8, scale float32[channels], dequantised float32)."""
    flat = w.reshape(w.shape[0], -1).astype(np.float32)
    scale = (np.abs(flat).max(axis=1) / 127.0).astype(np.float32)
    scale[scale == 0] = 1.0
    q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    deq = (q.astype(np.float32) * scale[:, None]).astype(np.float32)
    return q.reshape(w.shape), scale, deq.reshape(w.shape)


def apply_int8(g: Graph):
    """Rounds conv/linear weights to int8 (stored on the op for writing); the graph keeps the
    dequantised float values, so the reference computes exactly what the phone computes."""
    for op in g.compute_ops():
        if op.kind in ("conv", "linear"):
            q, scale, deq = quantize_int8(op.tensors[0])
            op.attrs["int8"] = (q, scale)
            op.tensors[0] = deq


def op_params(g: Graph, op) -> tuple[list, list]:
    """(int params, float params) in the layout java/phone/kp/Ops.java expects."""
    act, a, b = op.act
    k = op.kind
    if k in ("conv",):
        ic, ih, iw = g.values[op.inputs[0]].chw()
        oc, oh, ow = g.values[op.output].chw()
        w = op.tensors[0]
        at = op.attrs
        return ([ic, ih, iw, oc, oh, ow, w.shape[2], w.shape[3], *at["stride"], *at["padding"],
                 *at["dilation"], at["groups"], act], [a, b])
    if k == "linear":
        w = op.tensors[0]
        return [w.shape[1], w.shape[0], act], [a, b]
    if k == "affine":
        c = op.tensors[0].size
        return [c, g.values[op.inputs[0]].size // c, act], [a, b]
    if k == "act":
        return [g.values[op.output].size, act], [a, b]
    if k in ("maxpool", "avgpool"):
        ic, ih, iw = g.values[op.inputs[0]].chw()
        oc, oh, ow = g.values[op.output].chw()
        at = op.attrs
        base = [ic, ih, iw, oh, ow, *at["kernel"], *at["stride"], *at["padding"]]
        if k == "maxpool":
            return base + list(at["dilation"]), []
        return base + [int(at["count_include_pad"]), at["divisor"]], []
    if k in ("adaptive_avg", "adaptive_max"):
        ic, ih, iw = g.values[op.inputs[0]].chw()
        oc, oh, ow = g.values[op.output].chw()
        return [ic, ih, iw, oh, ow], []
    if k in ("add", "mul"):
        c, h, w = g.values[op.inputs[0]].chw()
        return [g.values[op.output].size, op.attrs["mode"], c, h * w, act], [a, b]
    if k == "concat":
        return [len(op.inputs)] + [g.values[i].size for i in op.inputs], []
    if k in ("softmax", "log_softmax"):
        return [g.values[op.output].size], []
    if k == "scalar":
        return [g.values[op.output].size, act], [op.attrs["mul"], op.attrs["add"], a, b]
    raise ValueError(f"cannot serialise op {k}")


def _ints(v) -> bytes:
    return struct.pack(f">i{len(v)}i", len(v), *[int(x) for x in v])


def _floats(v) -> bytes:
    return struct.pack(">i", len(v)) + np.asarray(v, dtype=">f4").tobytes()


def _utf(s: str) -> bytes:
    b = s.encode("ascii", "replace")[:200]
    return struct.pack(">H", len(b)) + b


def model_bytes(g: Graph) -> tuple[bytes, dict]:
    """Serialises the graph. Returns (bytes, info) with the memory plan."""
    slot_sizes, where = g.plan()
    slot = lambda vid: where[g.values[vid].storage]  # noqa: E731
    ops = g.compute_ops()
    out = bytearray(struct.pack(">ii", MODEL_MAGIC, VERSION))
    out += _ints([max(1, s) for s in slot_sizes])
    out += struct.pack(">iiii", slot(g.input), g.values[g.input].size, slot(g.output), g.values[g.output].size)
    out += struct.pack(">i", len(ops))
    for op in ops:
        ip, fp = op_params(g, op)
        out += struct.pack(">i", OP_CODES[op.kind]) + _utf(op.name)
        out += _ints([slot(i) for i in op.inputs]) + struct.pack(">i", slot(op.output))
        out += _ints(ip) + _floats(fp)
        out += struct.pack(">i", len(op.tensors))
        for ti, t in enumerate(op.tensors):
            if ti == 0 and "int8" in op.attrs:
                q, scale = op.attrs["int8"]
                out += struct.pack(">bii", 1, q.size, scale.size) + scale.astype(">f4").tobytes()
                out += q.astype(np.int8).tobytes()
            else:
                out += struct.pack(">bi", 0, t.size) + np.ascontiguousarray(t, dtype=">f4").tobytes()
    info = {"slots": [int(s) for s in slot_sizes], "buffer_floats": int(sum(slot_sizes))}
    return bytes(out), info


def quantize_inputs(x: np.ndarray):
    """Per-channel uint8 (channel = dim 1 of (N,C,H,W); one channel otherwise).
    Returns (q uint8 (N, size), scale, offset, dequantised float32 like x)."""
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    if x.ndim == 4:
        c = x.shape[1]
        per = x.reshape(n, c, -1).transpose(1, 0, 2).reshape(c, -1)
    else:
        c = 1
        per = x.reshape(1, -1)
    lo = per.min(axis=1).astype(np.float32)
    hi = per.max(axis=1).astype(np.float32)
    scale = ((hi - lo) / np.float32(255)).astype(np.float32)
    scale[scale == 0] = 1.0
    xs = x.reshape(n, c, -1)
    q = np.clip(np.round((xs - lo[None, :, None]) / scale[None, :, None]), 0, 255).astype(np.uint8)
    deq = (q.astype(np.float32) * scale[None, :, None] + lo[None, :, None]).astype(np.float32)
    return q.reshape(n, -1), scale, lo, deq.reshape(x.shape)


def inputs_bytes(x: np.ndarray, labels, dtype: str) -> tuple[bytes, np.ndarray]:
    """Returns (inputs.bin bytes, the float32 inputs the phone will actually see)."""
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    size = int(np.prod(x.shape[1:]))
    lab = np.full(n, -1, dtype=np.int64) if labels is None else np.asarray(labels, dtype=np.int64).reshape(n)
    if dtype == "uint8":
        q, scale, offset, seen = quantize_inputs(x)
        out = struct.pack(">iiiiib", INPUTS_MAGIC, VERSION, n, size, scale.size, 1)
        out += scale.astype(">f4").tobytes() + offset.astype(">f4").tobytes() + q.tobytes()
    elif dtype == "float32":
        seen = x
        out = struct.pack(">iiiiib", INPUTS_MAGIC, VERSION, n, size, 1, 0)
        out += x.reshape(n, -1).astype(">f4").tobytes()
    else:
        raise ValueError(f"input_dtype must be 'uint8' or 'float32', not {dtype!r}")
    out += lab.astype(">i4").tobytes()
    return out, seen


def reference_bytes(outputs: np.ndarray, full: bool) -> bytes:
    """ref.bin: the PC's outputs, so the phone can check its own (top-1 always, values if full).
    int magic "RBR1", int n, int k, byte full, int top1[n], [float out[n*k]]"""
    out = np.asarray(outputs, dtype=np.float64)
    n, k = out.shape
    b = struct.pack(">iiib", REF_MAGIC, n, k, 1 if full else 0)
    b += out.argmax(1).astype(">i4").tobytes()
    if full:
        b += out.astype(">f4").tobytes()
    return b


def class_names_bytes(names) -> bytes:
    """classes.bin: the names the phone's results page shows instead of class numbers.
    Kept short (24 characters) and limited to characters every phone font has a chance of drawing."""
    out = bytearray(struct.pack(">i", len(names)))
    for name in names:
        clean = "".join(ch if 0x20 <= ord(ch) < 0xFFFF and not 0xD800 <= ord(ch) <= 0xDFFF else "?"
                        for ch in str(name))[:24]
        b = clean.encode("utf-8")          # same bytes as modified UTF-8: no NUL, no 4-byte characters
        out += struct.pack(">H", len(b)) + b
    return bytes(out)


def config_text(settings: dict) -> str:
    return "".join(f"{k}={v}\n" for k, v in settings.items())
