"""The intermediate representation: values (tensors) and operations, plus the graph passes.

Tensors are batch-size-1 and stored flat in C,H,W order, exactly like PyTorch's contiguous
layout, so a reshape/flatten never moves data: it is an "alias" sharing the same storage.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Activation codes, shared with java/phone/kp/Ops.java.
ACT_NONE, ACT_RELU, ACT_CLAMP, ACT_LEAKY, ACT_SIGMOID, ACT_TANH = 0, 1, 2, 3, 4, 5
ACT_HARDSIGMOID, ACT_HARDSWISH, ACT_SILU, ACT_GELU, ACT_GELU_TANH, ACT_ELU = 6, 7, 8, 9, 10, 11
ACT_NAMES = {
    ACT_NONE: "none", ACT_RELU: "relu", ACT_CLAMP: "clamp", ACT_LEAKY: "leaky_relu",
    ACT_SIGMOID: "sigmoid", ACT_TANH: "tanh", ACT_HARDSIGMOID: "hardsigmoid",
    ACT_HARDSWISH: "hardswish", ACT_SILU: "silu", ACT_GELU: "gelu", ACT_GELU_TANH: "gelu_tanh",
    ACT_ELU: "elu",
}

# Ops that can absorb a following activation.
FUSABLE = {"conv", "linear", "affine", "add", "mul", "scalar"}


@dataclass
class Value:
    id: int
    shape: tuple          # without the batch dimension
    storage: int          # values sharing a storage are views of the same data

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    def chw(self) -> tuple:
        """(C, H, W) view: (C,H,W) as is, (K,) -> (K,1,1)."""
        s = self.shape
        if len(s) == 3:
            return tuple(s)
        if len(s) == 1:
            return (s[0], 1, 1)
        if len(s) == 0:
            return (1, 1, 1)
        if len(s) == 2:
            return (s[0], s[1], 1)
        raise ValueError(f"unsupported tensor rank {len(s)}: {s}")


@dataclass
class Op:
    kind: str             # conv, linear, affine, act, maxpool, avgpool, adaptive_avg, adaptive_max,
                          # add, mul, concat, softmax, log_softmax, scalar, alias
    name: str
    inputs: list
    output: int
    attrs: dict = field(default_factory=dict)
    tensors: list = field(default_factory=list)   # numpy float32 arrays
    act: tuple = (ACT_NONE, 0.0, 0.0)

    def params(self) -> int:
        return int(sum(t.size for t in self.tensors))


class Graph:
    def __init__(self):
        self.values: dict[int, Value] = {}
        self.ops: list[Op] = []
        self.input: int | None = None
        self.output: int | None = None
        self._next_value = 0
        self._next_storage = 0

    # ---- building ----
    def new_value(self, shape, storage: int | None = None) -> int:
        if storage is None:
            storage = self._next_storage
            self._next_storage += 1
        vid = self._next_value
        self._next_value += 1
        self.values[vid] = Value(vid, tuple(int(d) for d in shape), storage)
        return vid

    def alias(self, src: int, shape, name: str) -> int:
        vid = self.new_value(shape, storage=self.values[src].storage)
        self.ops.append(Op("alias", name, [src], vid))
        return vid

    # ---- queries ----
    def consumers(self, vid: int) -> list:
        return [op for op in self.ops if vid in op.inputs]

    def producer(self, vid: int):
        for op in self.ops:
            if op.output == vid:
                return op
        return None

    def compute_ops(self) -> list:
        return [op for op in self.ops if op.kind != "alias"]

    def param_count(self) -> int:
        return sum(op.params() for op in self.ops)

    # ---- passes ----
    def fold_batchnorm(self):
        """conv/linear followed by a (BatchNorm) affine: scale the weights instead."""
        changed = True
        while changed:
            changed = False
            for op in list(self.ops):
                if op.kind != "affine" or not op.attrs.get("from_bn"):
                    continue
                prev = self.producer(op.inputs[0])
                if prev is None or prev.kind not in ("conv", "linear") or prev.act[0] != ACT_NONE:
                    continue
                if len(self.consumers(prev.output)) != 1 or prev.output == self.output:
                    continue
                scale, shift = op.tensors
                w = prev.tensors[0]
                b = prev.tensors[1] if prev.tensors[1].size else np.zeros(w.shape[0], np.float32)
                w = (w.astype(np.float64) * scale.reshape((-1,) + (1,) * (w.ndim - 1))).astype(np.float32)
                b = (b.astype(np.float64) * scale + shift).astype(np.float32)
                prev.tensors = [w, b]
                prev.output = op.output
                prev.act = op.act
                self.ops.remove(op)
                changed = True

    def fuse_activations(self):
        """An activation right after conv/linear/affine/add/mul/scalar runs inside that op."""
        changed = True
        while changed:
            changed = False
            for op in list(self.ops):
                if op.kind != "act":
                    continue
                prev = self.producer(op.inputs[0])
                if prev is None or prev.kind not in FUSABLE or prev.act[0] != ACT_NONE:
                    continue
                if len(self.consumers(prev.output)) != 1 or prev.output == self.output:
                    continue
                prev.act = op.act
                prev.output = op.output
                self.ops.remove(op)
                changed = True

    def remove_dead(self):
        """Drop ops whose results never reach the output."""
        needed = {self.output}
        keep = []
        for op in reversed(self.ops):
            if op.output in needed:
                keep.append(op)
                needed.update(op.inputs)
        self.ops = list(reversed(keep))

    # ---- memory plan ----
    def plan(self):
        """Assigns every storage to a reusable buffer ("slot").

        Returns (slot_sizes, storage_to_slot). A slot is reused once all readers of its
        previous tensor have run; an op's output never shares a slot with its own inputs.
        """
        ops = self.compute_ops()
        storage_size: dict[int, int] = {}
        for v in self.values.values():
            storage_size[v.storage] = max(storage_size.get(v.storage, 0), v.size)
        last_use: dict[int, int] = {}
        for k, op in enumerate(ops):
            for vid in op.inputs:
                last_use[self.values[vid].storage] = k
        out_storage = self.values[self.output].storage
        last_use[out_storage] = len(ops) + 1

        slot_sizes: list[int] = []
        free: list[int] = []
        where: dict[int, int] = {}

        def allocate(storage):
            need = storage_size[storage]
            fits = [s for s in free if slot_sizes[s] >= need]
            if fits:
                s = min(fits, key=lambda i: slot_sizes[i])
            elif free:
                s = max(free, key=lambda i: slot_sizes[i])
                slot_sizes[s] = need
            else:
                slot_sizes.append(need)
                s = len(slot_sizes) - 1
            if s in free:
                free.remove(s)
            where[storage] = s

        allocate(self.values[self.input].storage)
        for k, op in enumerate(ops):
            allocate(self.values[op.output].storage)
            for vid in set(op.inputs):
                st = self.values[vid].storage
                if last_use.get(st) == k and st in where and where[st] not in free:
                    free.append(where[st])
        return slot_sizes, where

    def validate(self):
        if self.input is None or self.output is None:
            raise ValueError("graph has no input or output")
        if not self.compute_ops():
            raise ValueError("the model does not compute anything (output is the input)")
        if self.values[self.output].storage == self.values[self.input].storage:
            raise ValueError("the model's output is a view of its input")
