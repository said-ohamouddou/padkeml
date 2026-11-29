"""Runs a retrobench Graph with PyTorch in float64: the reference the phone's output is checked against.

It executes exactly what the phone executes (folded BatchNorm, fused activations, int8-rounded
weights if chosen), so differences from the phone are only floating-point rounding.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .graph import (
    ACT_CLAMP, ACT_ELU, ACT_GELU, ACT_GELU_TANH, ACT_HARDSIGMOID, ACT_HARDSWISH, ACT_LEAKY,
    ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_SILU, ACT_TANH, Graph,
)


def apply_act(x: torch.Tensor, act) -> torch.Tensor:
    code, a, b = act
    if code == ACT_NONE:
        return x
    if code == ACT_RELU:
        return torch.relu(x)
    if code == ACT_CLAMP:
        return torch.clamp(x, a, b)
    if code == ACT_LEAKY:
        return F.leaky_relu(x, a)
    if code == ACT_SIGMOID:
        return torch.sigmoid(x)
    if code == ACT_TANH:
        return torch.tanh(x)
    if code == ACT_HARDSIGMOID:
        return torch.clamp(x + 3, 0, 6) / 6
    if code == ACT_HARDSWISH:
        return x * torch.clamp(x + 3, 0, 6) / 6
    if code == ACT_SILU:
        return x * torch.sigmoid(x)
    if code == ACT_GELU:
        return F.gelu(x)
    if code == ACT_GELU_TANH:
        return F.gelu(x, approximate="tanh")
    if code == ACT_ELU:
        return F.elu(x, a)
    raise ValueError(f"unknown activation {code}")


@torch.no_grad()
def run_graph(g: Graph, inputs: np.ndarray) -> np.ndarray:
    """inputs: (N, ...) array matching the model input. Returns (N, output_size) float64."""
    x = torch.as_tensor(np.asarray(inputs), dtype=torch.float64)
    n = x.shape[0]
    vals = {g.input: x.reshape(n, *g.values[g.input].shape)}
    d = torch.float64

    def t(a):
        return torch.as_tensor(a, dtype=d)

    for op in g.ops:
        ins = [vals[i] for i in op.inputs]
        out_shape = g.values[op.output].shape
        a = ins[0]
        k = op.kind
        if k == "alias":
            y = a.reshape(n, *out_shape)
        elif k == "conv":
            w, b = op.tensors
            y = F.conv2d(a, t(w), t(b) if b.size else None, op.attrs["stride"], op.attrs["padding"],
                         op.attrs["dilation"], op.attrs["groups"])
        elif k == "linear":
            w, b = op.tensors
            y = F.linear(a.reshape(n, -1), t(w), t(b) if b.size else None)
        elif k == "affine":
            scale, shift = op.tensors
            c = scale.size
            y = a.reshape(n, c, -1) * t(scale)[None, :, None] + t(shift)[None, :, None]
        elif k == "act":
            y = a
        elif k == "maxpool":
            at = op.attrs
            y = F.max_pool2d(a, at["kernel"], at["stride"], at["padding"], at["dilation"], at["ceil_mode"])
        elif k == "avgpool":
            at = op.attrs
            y = F.avg_pool2d(a, at["kernel"], at["stride"], at["padding"], at["ceil_mode"],
                             at["count_include_pad"], at["divisor"] or None)
        elif k == "adaptive_avg":
            oc, oh, ow = g.values[op.output].chw()
            y = F.adaptive_avg_pool2d(a, (oh, ow))
        elif k == "adaptive_max":
            oc, oh, ow = g.values[op.output].chw()
            y = F.adaptive_max_pool2d(a, (oh, ow))
        elif k in ("add", "mul"):
            b = ins[1]
            if op.attrs["mode"] == 1:
                b = b.reshape(n, -1, 1, 1)
            y = a + b if k == "add" else a * b
        elif k == "concat":
            y = torch.cat([v.reshape(n, -1) for v in ins], 1)
        elif k == "softmax":
            y = torch.softmax(a.reshape(n, -1), 1)
        elif k == "log_softmax":
            y = torch.log_softmax(a.reshape(n, -1), 1)
        elif k == "scalar":
            y = a * op.attrs["mul"] + op.attrs["add"]
        else:
            raise ValueError(f"unknown op {k}")
        y = apply_act(y, op.act).reshape(n, *out_shape)
        vals[op.output] = y
    return vals[g.output].reshape(n, -1).numpy()
