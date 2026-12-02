"""The phone's "Try it" preprocessing, reproduced exactly on the PC.

The phone turns a camera snapshot or a photo into the model's input with java/phone/kp/Photo.java;
`prepare_photo` does the same integer maths, so you can measure on the PC the accuracy your model
will have on photos prepared by the phone (and the tests check that both give identical inputs).
"""

from __future__ import annotations

import numpy as np

GREY_WEIGHTS = (299, 587, 114)          # per 1000, as Photo.java


def photo_settings(photo, input_shape) -> dict | None:
    """Checks export(photo=...) against the input shape; returns {"mean": [...], "std": [...]} or None."""
    if photo is None:
        return None
    if len(input_shape) != 3 or input_shape[0] not in (1, 3):
        raise ValueError(f"photo= needs image inputs (1 or 3 channels, H, W), not {tuple(input_shape)}")
    try:
        mean, std = photo["mean"], photo["std"]
    except (TypeError, KeyError):
        raise ValueError("photo must be dict(mean=[...], std=[...]) (as torchvision's Normalize)") from None
    c = input_shape[0]
    try:
        mean = [float(v) for v in np.broadcast_to(np.asarray(mean, dtype=np.float64).reshape(-1), (c,))]
        std = [float(v) for v in np.broadcast_to(np.asarray(std, dtype=np.float64).reshape(-1), (c,))]
    except ValueError:
        raise ValueError(f"photo mean and std need 1 or {c} values (one per input channel)") from None
    if any(not np.isfinite(v) or v <= 0 for v in std) or any(not np.isfinite(v) for v in mean):
        raise ValueError("photo std must be > 0 and mean finite")
    return {"mean": mean, "std": std}


def crop_box(src_w: int, src_h: int, h: int, w: int) -> tuple[int, int, int, int]:
    """The centred part of the source with the input's aspect ratio: (left, top, width, height)."""
    if src_w * h > src_h * w:          # source wider than the input: crop the sides
        cw, ch = src_h * w // h, src_h
    else:
        cw, ch = src_w, src_w * h // w
    cw, ch = max(cw, 1), max(ch, 1)
    return (src_w - cw) // 2, (src_h - ch) // 2, cw, ch


def _bounds(src: int, dst: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(dst, dtype=np.int64)
    lo = t * src // dst
    return lo, np.maximum(lo + 1, (t + 1) * src // dst)


def prepare_photo(image, input_shape, mean, std) -> np.ndarray:
    """A photo as the phone gives it to the model: (C, H, W) float32.

    image: a PIL image or an (height, width, 3) uint8 RGB array. input_shape: (C, H, W) with C = 1 or 3.
    The centre of the photo with the input's aspect ratio is cut out, each input pixel is the average
    (rounded down) of its box of photo pixels, grey for one channel, then (pixel / 255 - mean) / std.
    """
    a = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError("image must be a PIL image or an (height, width, 3) uint8 array")
    s = photo_settings({"mean": mean, "std": std}, input_shape)
    c, h, w = (int(v) for v in input_shape)
    left, top, cw, ch = crop_box(a.shape[1], a.shape[0], h, w)
    sq = a[top:top + ch, left:left + cw].astype(np.int64)
    sums = np.zeros((ch + 1, cw + 1, 3), np.int64)
    sums[1:, 1:] = sq.cumsum(0).cumsum(1)
    y0, y1 = _bounds(ch, h)
    x0, x1 = _bounds(cw, w)
    box = sums[y1][:, x1] - sums[y0][:, x1] - sums[y1][:, x0] + sums[y0][:, x0]
    avg = box // ((y1 - y0)[:, None] * (x1 - x0)[None, :])[..., None]            # (h, w, 3) ints
    if c == 1:
        g = GREY_WEIGHTS
        avg = ((avg[..., 0] * g[0] + avg[..., 1] * g[1] + avg[..., 2] * g[2]) // 1000)[..., None]
    out = np.empty((c, h, w), np.float32)
    for k in range(c):
        mul = np.float32(1) / (np.float32(255) * np.float32(s["std"][k]))       # float32 steps, as Java
        add = np.float32(s["mean"][k]) / np.float32(s["std"][k])
        out[k] = avg[..., k].astype(np.float32) * mul - add
    return out
