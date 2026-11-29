"""PyTorch model -> retrobench Graph, using torch.fx symbolic tracing."""

from __future__ import annotations

import operator

import numpy as np
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.fx.passes.shape_prop import ShapeProp

from .graph import (
    ACT_CLAMP, ACT_ELU, ACT_GELU, ACT_GELU_TANH, ACT_HARDSIGMOID, ACT_HARDSWISH, ACT_LEAKY,
    ACT_RELU, ACT_SIGMOID, ACT_SILU, ACT_TANH, Graph, Op,
)


class UnsupportedModelError(Exception):
    """The model uses something retrobench cannot run on a phone. The message lists every problem."""


BIG = 3.0e38  # stands in for "no bound" in clamp


def _torch_fns(*names):
    """torch functions that exist in this PyTorch version (some were added in 2.x)."""
    return tuple(getattr(torch, n) for n in names if hasattr(torch, n))


_MAXPOOL = (F.max_pool2d,) + _torch_fns("max_pool2d")
_AVGPOOL = (F.avg_pool2d,) + _torch_fns("avg_pool2d")
_CAT = _torch_fns("cat", "concat", "concatenate")


def _f32(t) -> np.ndarray:
    return t.detach().cpu().to(torch.float32).numpy().copy()


def _pair(v):
    if isinstance(v, (tuple, list)):
        return (int(v[0]), int(v[1])) if len(v) == 2 else (int(v[0]), int(v[0]))
    return (int(v), int(v))


# ---------------------------------------------------------------- activations

def _activation(kind, target, args, kwargs, module=None):
    """(act_code, a, b) if this node is an activation, else None."""
    m = module
    if m is not None:
        if isinstance(m, nn.ReLU):
            return (ACT_RELU, 0.0, 0.0)
        if isinstance(m, nn.ReLU6):
            return (ACT_CLAMP, 0.0, 6.0)
        if isinstance(m, nn.Hardtanh):
            return (ACT_CLAMP, float(m.min_val), float(m.max_val))
        if isinstance(m, nn.LeakyReLU):
            return (ACT_LEAKY, float(m.negative_slope), 0.0)
        if isinstance(m, nn.Sigmoid):
            return (ACT_SIGMOID, 0.0, 0.0)
        if isinstance(m, nn.Tanh):
            return (ACT_TANH, 0.0, 0.0)
        if isinstance(m, nn.Hardsigmoid):
            return (ACT_HARDSIGMOID, 0.0, 0.0)
        if isinstance(m, nn.Hardswish):
            return (ACT_HARDSWISH, 0.0, 0.0)
        if isinstance(m, nn.SiLU):
            return (ACT_SILU, 0.0, 0.0)
        if isinstance(m, nn.GELU):
            return (ACT_GELU_TANH if m.approximate == "tanh" else ACT_GELU, 0.0, 0.0)
        if isinstance(m, nn.ELU):
            return (ACT_ELU, float(m.alpha), 0.0)
        return None

    def arg(i, name, default):
        if len(args) > i:
            return args[i]
        return kwargs.get(name, default)

    name = target if kind == "call_method" else getattr(target, "__name__", str(target))
    if kind == "call_method":
        table = {"relu": ACT_RELU, "relu_": ACT_RELU, "sigmoid": ACT_SIGMOID, "sigmoid_": ACT_SIGMOID,
                 "tanh": ACT_TANH, "tanh_": ACT_TANH}
        if name in table:
            return (table[name], 0.0, 0.0)
        if name in ("clamp", "clamp_", "clip"):
            lo, hi = arg(1, "min", None), arg(2, "max", None)
            if isinstance(lo, (int, float, type(None))) and isinstance(hi, (int, float, type(None))):
                return (ACT_CLAMP, -BIG if lo is None else float(lo), BIG if hi is None else float(hi))
        return None

    if target in (F.relu,) + _torch_fns("relu", "relu_"):
        return (ACT_RELU, 0.0, 0.0)
    if target is F.relu6:
        return (ACT_CLAMP, 0.0, 6.0)
    if target in (F.hardtanh,):
        return (ACT_CLAMP, float(arg(1, "min_val", -1.0)), float(arg(2, "max_val", 1.0)))
    if target in _torch_fns("clamp", "clip"):
        lo, hi = arg(1, "min", None), arg(2, "max", None)
        if isinstance(lo, (int, float, type(None))) and isinstance(hi, (int, float, type(None))):
            return (ACT_CLAMP, -BIG if lo is None else float(lo), BIG if hi is None else float(hi))
        return None
    if target is F.leaky_relu:
        return (ACT_LEAKY, float(arg(1, "negative_slope", 0.01)), 0.0)
    if target in (torch.sigmoid, F.sigmoid):
        return (ACT_SIGMOID, 0.0, 0.0)
    if target in (torch.tanh, F.tanh):
        return (ACT_TANH, 0.0, 0.0)
    if target is F.hardsigmoid:
        return (ACT_HARDSIGMOID, 0.0, 0.0)
    if target is F.hardswish:
        return (ACT_HARDSWISH, 0.0, 0.0)
    if target is F.silu:
        return (ACT_SILU, 0.0, 0.0)
    if target is F.gelu:
        return (ACT_GELU_TANH if arg(1, "approximate", "none") == "tanh" else ACT_GELU, 0.0, 0.0)
    if target is F.elu:
        return (ACT_ELU, float(arg(1, "alpha", 1.0)), 0.0)
    return None


# ---------------------------------------------------------------- converter

class _Converter:
    def __init__(self, gm: fx.GraphModule):
        self.gm = gm
        self.modules = dict(gm.named_modules())
        self.g = Graph()
        self.env: dict = {}          # fx node -> ("v", value id) | ("c", tensor) | ("s", python value)
        self.problems: list[str] = []

    # ---- helpers ----
    def shape(self, node) -> tuple:
        meta = node.meta.get("tensor_meta")
        if meta is None or not hasattr(meta, "shape"):
            raise UnsupportedModelError(f"{node.name}: does not produce a single tensor")
        s = tuple(meta.shape)
        if len(s) >= 2:
            if s[0] != 1:
                raise UnsupportedModelError(f"{node.name}: batch dimension changed to {s[0]}")
            return s[1:]
        return s

    def val(self, a):
        """Value id for a tensor argument (or raise)."""
        if isinstance(a, fx.Node):
            e = self.env.get(a)
            if e is not None and e[0] == "v":
                return e[1]
        raise UnsupportedModelError("expected a tensor computed from the input")

    def kind_of(self, a):
        if isinstance(a, fx.Node):
            e = self.env.get(a)
            return e[0] if e else None
        if isinstance(a, (int, float)):
            return "n"
        return None

    def out(self, node, kind, inputs, attrs=None, tensors=None, act=None):
        vid = self.g.new_value(self.shape(node))
        op = Op(kind, node.name, list(inputs), vid, attrs or {}, tensors or [])
        if act is not None:
            op.act = act
        self.g.ops.append(op)
        self.env[node] = ("v", vid)
        return op

    # ---- main loop ----
    def run(self) -> Graph:
        skipped = 0
        for node in self.gm.graph.nodes:
            if any(self.env.get(a, (None,))[0] == "x" for a in node.all_input_nodes):
                self.env[node] = ("x", None)      # depends on an unsupported node: not a new problem
                skipped += 1
                continue
            try:
                self.visit(node)
            except UnsupportedModelError as e:
                self.problems.append(f"  - {node.name} ({self.describe(node)}): {e}")
                self.env[node] = ("x", None)
        if self.problems:
            more = f"\n  ({skipped} later nodes depend on these and were not checked)" if skipped else ""
            raise UnsupportedModelError(
                "retrobench cannot export this model:\n" + "\n".join(self.problems) + more
                + "\nSupported: Conv2d, Linear, BatchNorm, ReLU/ReLU6/LeakyReLU/Hardtanh/Sigmoid/Tanh/"
                "Hardsigmoid/Hardswish/SiLU/GELU/ELU, Max/Avg/Adaptive pooling, Dropout, Flatten/view/"
                "reshape, mean over H,W, add/mul (same shape, per channel or scalar), cat on channels, "
                "Softmax/LogSoftmax.")
        g = self.g
        g.fold_batchnorm()
        g.fuse_activations()
        g.remove_dead()
        g.validate()
        return g

    def describe(self, node):
        if node.op == "call_module":
            return type(self.modules[node.target]).__name__
        if node.op == "call_function":
            return getattr(node.target, "__name__", str(node.target))
        return f"{node.op} {node.target}"

    def visit(self, node):
        op = node.op
        if op == "placeholder":
            meta = node.meta.get("tensor_meta")
            if meta is None:
                self.env[node] = ("s", None)   # extra non-tensor argument with a default
                return
            if self.g.input is not None:
                raise UnsupportedModelError("only models with a single tensor input are supported")
            vid = self.g.new_value(self.shape(node))
            self.g.input = vid
            self.env[node] = ("v", vid)
            return
        if op == "get_attr":
            obj = self.gm
            for part in node.target.split("."):
                obj = getattr(obj, part)
            self.env[node] = ("c", obj.detach()) if isinstance(obj, torch.Tensor) else ("s", obj)
            return
        if op == "output":
            res = node.args[0]
            if not isinstance(res, fx.Node) or self.kind_of(res) != "v":
                raise UnsupportedModelError("the model must return a single tensor")
            self.g.output = self.val(res)
            return
        if op == "call_module":
            return self.visit_module(node, self.modules[node.target])
        if op in ("call_function", "call_method"):
            return self.visit_function(node)
        raise UnsupportedModelError(f"unknown node type {op}")

    # ---- modules ----
    def visit_module(self, node, m):
        x = node.args[0] if node.args else None
        act = _activation("call_module", None, (), {}, m)
        if act is not None:
            vid = self.val(x)
            self.out(node, "act", [vid], act=act)
            return
        if isinstance(m, (nn.Dropout, nn.Dropout2d, nn.Dropout1d, nn.AlphaDropout, nn.Identity)):
            self.env[node] = self.env[x]
            return
        if isinstance(m, (nn.Flatten, nn.Unflatten)):
            self.env[node] = ("v", self.g.alias(self.val(x), self.shape(node), node.name))
            return
        if isinstance(m, nn.Conv2d):
            if m.padding_mode != "zeros":
                raise UnsupportedModelError(f"padding_mode={m.padding_mode!r} (only 'zeros')")
            pad = self.conv_padding(m.padding, m.kernel_size, m.dilation)
            self.conv(node, x, m.weight, m.bias, m.stride, pad, m.dilation, m.groups)
            return
        if isinstance(m, nn.Linear):
            self.linear(node, x, m.weight, m.bias)
            return
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            if m.running_mean is None or m.running_var is None:
                raise UnsupportedModelError("BatchNorm without running statistics")
            self.batchnorm(node, x, m.running_mean, m.running_var, m.weight, m.bias, m.eps)
            return
        if isinstance(m, nn.MaxPool2d):
            if m.return_indices:
                raise UnsupportedModelError("return_indices=True")
            self.maxpool(node, x, m.kernel_size, m.stride, m.padding, m.dilation, m.ceil_mode)
            return
        if isinstance(m, nn.AvgPool2d):
            self.avgpool(node, x, m.kernel_size, m.stride, m.padding, m.ceil_mode,
                         m.count_include_pad, m.divisor_override)
            return
        if isinstance(m, nn.AdaptiveAvgPool2d):
            self.adaptive(node, x, "adaptive_avg")
            return
        if isinstance(m, nn.AdaptiveMaxPool2d):
            if m.return_indices:
                raise UnsupportedModelError("return_indices=True")
            self.adaptive(node, x, "adaptive_max")
            return
        if isinstance(m, (nn.Softmax, nn.LogSoftmax)):
            self.softmax(node, x, m.dim, isinstance(m, nn.LogSoftmax))
            return
        raise UnsupportedModelError("layer type not supported")

    # ---- functions and methods ----
    def visit_function(self, node):
        t, args, kw = node.target, node.args, node.kwargs
        kind = node.op
        name = t if kind == "call_method" else getattr(t, "__name__", "")

        def arg(i, key, default=None):
            return args[i] if len(args) > i else kw.get(key, default)

        # shape queries: x.size(), x.shape, x.dim(), and ints derived from them
        if (kind == "call_method" and name in ("size", "dim")) or (t is getattr and arg(1, "") in ("shape",)):
            self.env[node] = ("s", None)
            return
        inputs = node.all_input_nodes
        if inputs and all(self.env.get(a, (None,))[0] == "s" for a in inputs):
            self.env[node] = ("s", None)          # arithmetic on sizes (e.g. channels // groups)
            return

        act = _activation(kind, t, args, kw)
        if act is not None:
            self.out(node, "act", [self.val(args[0])], act=act)
            return

        # torchvision's stochastic depth: identity at inference time
        if getattr(t, "__name__", "") == "stochastic_depth":
            if arg(3, "training", True):
                raise UnsupportedModelError("stochastic_depth in training mode")
            self.env[node] = self.env[args[0]]
            return

        # no-ops and views
        if (kind == "call_method" and name in ("contiguous", "clone", "detach", "float")) or t in (
                F.dropout, F.dropout2d, F.alpha_dropout, torch.clone):
            self.env[node] = self.env[args[0]]
            return
        if (kind == "call_method" and name in ("view", "reshape", "flatten", "squeeze", "unsqueeze",
                                               "view_as", "reshape_as")) or t in (
                torch.flatten, torch.reshape, torch.squeeze, torch.unsqueeze):
            self.env[node] = ("v", self.g.alias(self.val(args[0]), self.shape(node), node.name))
            return

        if t in (F.conv2d,):
            w, b = arg(1, "weight"), arg(2, "bias")
            stride, pad, dil, groups = arg(3, "stride", 1), arg(4, "padding", 0), arg(5, "dilation", 1), arg(6, "groups", 1)
            wt = self.const(w)
            pad = self.conv_padding(pad, tuple(wt.shape[2:]), _pair(dil))
            self.conv(node, args[0], wt, self.const(b) if b is not None else None, stride, pad, dil, groups)
            return
        if t is F.linear:
            b = arg(2, "bias")
            self.linear(node, args[0], self.const(arg(1, "weight")), self.const(b) if b is not None else None)
            return
        if t is F.batch_norm:
            if arg(5, "training", False):
                raise UnsupportedModelError("batch_norm in training mode")
            w, b = arg(3, "weight"), arg(4, "bias")
            self.batchnorm(node, args[0], self.const(arg(1, "running_mean")), self.const(arg(2, "running_var")),
                           self.const(w) if w is not None else None, self.const(b) if b is not None else None,
                           arg(7, "eps", 1e-5))
            return
        if t in _MAXPOOL:
            if arg(6, "return_indices", False):
                raise UnsupportedModelError("return_indices=True")
            k = arg(1, "kernel_size")
            self.maxpool(node, args[0], k, arg(2, "stride", None), arg(3, "padding", 0), arg(4, "dilation", 1),
                         arg(5, "ceil_mode", False))
            return
        if t in _AVGPOOL:
            self.avgpool(node, args[0], arg(1, "kernel_size"), arg(2, "stride", None), arg(3, "padding", 0),
                         arg(4, "ceil_mode", False), arg(5, "count_include_pad", True), arg(6, "divisor_override", None))
            return
        if t is F.adaptive_avg_pool2d:
            self.adaptive(node, args[0], "adaptive_avg")
            return
        if t is F.adaptive_max_pool2d:
            if arg(2, "return_indices", False):
                raise UnsupportedModelError("return_indices=True")
            self.adaptive(node, args[0], "adaptive_max")
            return
        if t is torch.mean or (kind == "call_method" and name == "mean"):
            self.mean(node, args[0], arg(1, "dim"))
            return
        if t in _CAT:
            self.concat(node, arg(0, "tensors"), arg(1, "dim", 0))
            return
        if t in (F.softmax, torch.softmax, F.log_softmax, torch.log_softmax) or (
                kind == "call_method" and name in ("softmax", "log_softmax")):
            log = t in (F.log_softmax, torch.log_softmax) or name == "log_softmax"
            self.softmax(node, args[0], arg(1, "dim"), log)
            return
        if t in (operator.add, operator.iadd, torch.add) or (kind == "call_method" and name in ("add", "add_")):
            if arg(2, "alpha", 1) != 1:
                raise UnsupportedModelError("add with alpha")
            self.binary(node, args[0], args[1], "add")
            return
        if t in (operator.mul, operator.imul, torch.mul) or (kind == "call_method" and name in ("mul", "mul_")):
            self.binary(node, args[0], args[1], "mul")
            return
        if t in (operator.sub, operator.isub, torch.sub) or (kind == "call_method" and name == "sub"):
            a, b = args[0], args[1]
            if self.kind_of(a) == "v" and isinstance(b, (int, float)):
                self.out(node, "scalar", [self.val(a)], {"mul": 1.0, "add": -float(b)})
                return
            if isinstance(a, (int, float)) and self.kind_of(b) == "v":
                self.out(node, "scalar", [self.val(b)], {"mul": -1.0, "add": float(a)})
                return
            raise UnsupportedModelError("subtraction of two tensors")
        if t in (operator.truediv, operator.itruediv, torch.div) or (kind == "call_method" and name == "div"):
            a, b = args[0], args[1]
            if self.kind_of(a) == "v" and isinstance(b, (int, float)) and b != 0:
                self.out(node, "scalar", [self.val(a)], {"mul": 1.0 / float(b), "add": 0.0})
                return
            raise UnsupportedModelError("division (only tensor / number)")
        if t is operator.neg or (kind == "call_method" and name == "neg"):
            self.out(node, "scalar", [self.val(args[0])], {"mul": -1.0, "add": 0.0})
            return
        raise UnsupportedModelError("operation not supported")

    # ---- op builders ----
    def const(self, a) -> torch.Tensor:
        if isinstance(a, torch.Tensor):
            return a.detach()
        if isinstance(a, fx.Node) and self.env.get(a, (None,))[0] == "c":
            return self.env[a][1]
        raise UnsupportedModelError("weights must be parameters, not computed tensors")

    @staticmethod
    def conv_padding(padding, kernel, dilation):
        kh, kw = _pair(kernel)
        dh, dw = _pair(dilation)
        if isinstance(padding, str):
            if padding == "valid":
                return (0, 0)
            if padding == "same":
                th, tw = dh * (kh - 1), dw * (kw - 1)
                if th % 2 or tw % 2:
                    raise UnsupportedModelError("padding='same' with an even kernel (asymmetric padding)")
                return (th // 2, tw // 2)
            raise UnsupportedModelError(f"padding={padding!r}")
        return _pair(padding)

    def conv(self, node, x, weight, bias, stride, pad, dilation, groups):
        vid = self.val(x)
        c, h, w = self.g.values[vid].chw()
        if len(self.g.values[vid].shape) != 3:
            raise UnsupportedModelError("Conv2d input must be (N, C, H, W)")
        wt = _f32(weight)
        b = _f32(bias) if bias is not None else np.zeros(0, np.float32)
        op = self.out(node, "conv", [vid], {
            "stride": _pair(stride), "padding": _pair(pad), "dilation": _pair(dilation), "groups": int(groups),
        }, [wt, b])
        oc, oh, ow = self.g.values[op.output].chw()
        if wt.shape[0] != oc or wt.shape[1] * groups != c:
            raise UnsupportedModelError("unexpected weight shape")

    def linear(self, node, x, weight, bias):
        vid = self.val(x)
        shp = self.g.values[vid].shape
        if len(shp) != 1 and not all(d == 1 for d in shp[:-1]):
            raise UnsupportedModelError(f"Linear on a tensor of shape {shp} (flatten it first)")
        wt = _f32(weight)
        b = _f32(bias) if bias is not None else np.zeros(0, np.float32)
        self.out(node, "linear", [vid], {}, [wt, b])

    def batchnorm(self, node, x, mean, var, weight, bias, eps):
        vid = self.val(x)
        mean, var = mean.double(), var.double()
        gamma = weight.double() if weight is not None else torch.ones_like(mean)
        beta = bias.double() if bias is not None else torch.zeros_like(mean)
        scale = gamma / torch.sqrt(var + eps)
        shift = beta - mean * scale
        self.out(node, "affine", [vid], {"from_bn": True}, [_f32(scale), _f32(shift)])

    def maxpool(self, node, x, k, stride, pad, dil, ceil_mode):
        vid = self.val(x)
        k = _pair(k)
        self.out(node, "maxpool", [vid], {
            "kernel": k, "stride": _pair(stride if stride not in (None, [], ()) else k), "padding": _pair(pad),
            "dilation": _pair(dil), "ceil_mode": bool(ceil_mode)})

    def avgpool(self, node, x, k, stride, pad, ceil_mode, cip, divisor):
        vid = self.val(x)
        k = _pair(k)
        self.out(node, "avgpool", [vid], {
            "kernel": k, "stride": _pair(stride if stride not in (None, [], ()) else k), "padding": _pair(pad),
            "ceil_mode": bool(ceil_mode), "count_include_pad": bool(cip),
            "divisor": int(divisor) if divisor else 0})

    def adaptive(self, node, x, kind):
        vid = self.val(x)
        if len(self.g.values[vid].shape) != 3:
            raise UnsupportedModelError("adaptive pooling input must be (N, C, H, W)")
        self.out(node, kind, [vid])

    def mean(self, node, x, dim):
        vid = self.val(x)
        if len(self.g.values[vid].shape) != 3:
            raise UnsupportedModelError("mean is only supported over H and W of an (N, C, H, W) tensor")
        dims = dim if isinstance(dim, (tuple, list)) else [dim]
        dims = sorted(int(d) % 4 for d in dims)
        if dims != [2, 3]:
            raise UnsupportedModelError(f"mean over dims {dim} (only H and W)")
        self.out(node, "adaptive_avg", [vid])

    def concat(self, node, tensors, dim):
        vids = [self.val(t) for t in tensors]
        rank = len(self.g.values[vids[0]].shape) + 1
        if int(dim) % rank != 1:
            raise UnsupportedModelError("cat is only supported along the channel dimension")
        self.out(node, "concat", vids)

    def softmax(self, node, x, dim, log):
        vid = self.val(x)
        shp = self.g.values[vid].shape
        rank = len(shp) + 1
        if dim is None or int(dim) % rank != 1 or any(d != 1 for d in shp[1:]):
            raise UnsupportedModelError("softmax is only supported over classes (dim=1 of (N, K))")
        self.out(node, "log_softmax" if log else "softmax", [vid])

    def binary(self, node, a, b, kind):
        ka, kb = self.kind_of(a), self.kind_of(b)
        if ka != "v" and kb == "v":
            a, b, ka, kb = b, a, kb, ka
        if ka != "v":
            raise UnsupportedModelError(f"{kind} without a tensor computed from the input")
        va = self.val(a)
        shape_a = self.g.values[va].shape
        if isinstance(b, (int, float)):
            attrs = {"mul": float(b), "add": 0.0} if kind == "mul" else {"mul": 1.0, "add": float(b)}
            self.out(node, "scalar", [va], attrs)
            return
        if kb == "c":
            ct = self.env[b][1].to(torch.float32)
            c = self.g.values[va].chw()[0]
            if ct.numel() == 1:
                v = float(ct.reshape(-1)[0])
                attrs = {"mul": v, "add": 0.0} if kind == "mul" else {"mul": 1.0, "add": v}
                self.out(node, "scalar", [va], attrs)
                return
            if ct.numel() == c and (ct.dim() <= 1 or all(d == 1 for d in ct.shape[-2:])):
                ones, zeros = np.ones(c, np.float32), np.zeros(c, np.float32)
                v = _f32(ct.reshape(-1))
                tensors = [v, zeros] if kind == "mul" else [ones, v]
                self.out(node, "affine", [va], {}, tensors)
                return
            raise UnsupportedModelError(f"{kind} with a constant of shape {tuple(ct.shape)}")
        if kb != "v":
            raise UnsupportedModelError(f"{kind} with an unsupported operand")
        vb = self.val(b)
        shape_b = self.g.values[vb].shape
        out_shape = self.shape(node)
        if shape_a == shape_b:
            self.out(node, kind, [va, vb], {"mode": 0})
            return
        # one operand per channel: (C,1,1) against (C,H,W)
        for big, small, sb in ((va, vb, shape_b), (vb, va, shape_a)):
            big_shape = self.g.values[big].shape
            if (len(big_shape) == 3 and tuple(out_shape) == tuple(big_shape)
                    and int(np.prod(sb)) == big_shape[0] and (len(sb) == 1 or all(d == 1 for d in sb[1:]))):
                self.out(node, kind, [big, small], {"mode": 1})
                return
        raise UnsupportedModelError(f"{kind} of shapes {shape_a} and {shape_b} (only equal or per-channel)")


def convert(model: nn.Module, example: torch.Tensor) -> Graph:
    """Traces `model` (in eval mode, on CPU) with a batch-1 example input and builds the Graph."""
    try:
        gm = fx.symbolic_trace(model)
    except Exception as e:  # noqa: BLE001 - fx raises many kinds of errors
        raise UnsupportedModelError(
            f"torch.fx could not trace the model ({type(e).__name__}: {e}).\n"
            "retrobench needs a model whose forward() has no data-dependent Python control flow. "
            "You can also pass an already traced torch.fx.GraphModule.") from e
    ShapeProp(gm).propagate(example)
    return _Converter(gm).run()


def macs(g: Graph, op: Op) -> int:
    """Multiply-accumulates of one op (0 for cheap element-wise ops)."""
    if op.kind == "conv":
        oc, oh, ow = g.values[op.output].chw()
        w = op.tensors[0]
        return int(oc * oh * ow * w.shape[1] * w.shape[2] * w.shape[3])
    if op.kind == "linear":
        w = op.tensors[0]
        return int(w.shape[0] * w.shape[1])
    return 0


__all__ = ["convert", "UnsupportedModelError", "macs"]
