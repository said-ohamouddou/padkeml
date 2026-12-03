"""The phone's "Try it" preprocessing, reproduced exactly on the PC.

The phone turns a camera snapshot or a photo into the model's input with java/phone/kp/Photo.java,
or, for digit models (photo=dict(..., digits=True)), with java/phone/kp/Digits.java. `prepare_photo`
does the same maths (integers, and float32 in the same order as Java), so you can measure on the PC
the accuracy your model will have on photos prepared by the phone; the tests check that both give
identical inputs.
"""

from __future__ import annotations

from collections import deque

import numpy as np

GREY_WEIGHTS = (299, 587, 114)          # per 1000, as Photo.java
F = np.float32

# Digit models (Digits.java)
DIGIT_SHAPE = (1, 28, 28)
MAX_SIDE = 240                          # pictures are shrunk until their longer side is at most this
CAMERA_CROP = F(0.8)                    # camera pictures: the centre square covering this much of the short side
BIG_PHOTO = 800 * 600                   # photos with more pixels are treated as camera photos


def photo_settings(photo, input_shape) -> dict | None:
    """Checks export(photo=...) against the input shape; returns {"mean", "std", "digits"} or None."""
    if photo is None:
        return None
    if len(input_shape) != 3 or input_shape[0] not in (1, 3):
        raise ValueError(f"photo= needs image inputs (1 or 3 channels, H, W), not {tuple(input_shape)}")
    try:
        mean, std = photo["mean"], photo["std"]
    except (TypeError, KeyError):
        raise ValueError("photo must be dict(mean=[...], std=[...]) (as torchvision's Normalize)") from None
    unknown = set(photo) - {"mean", "std", "digits"}
    if unknown:
        raise ValueError(f"photo has unknown keys {sorted(unknown)}: use mean, std and digits")
    c = input_shape[0]
    try:
        mean = [float(v) for v in np.broadcast_to(np.asarray(mean, dtype=np.float64).reshape(-1), (c,))]
        std = [float(v) for v in np.broadcast_to(np.asarray(std, dtype=np.float64).reshape(-1), (c,))]
    except ValueError:
        raise ValueError(f"photo mean and std need 1 or {c} values (one per input channel)") from None
    if any(not np.isfinite(v) or v <= 0 for v in std) or any(not np.isfinite(v) for v in mean):
        raise ValueError("photo std must be > 0 and mean finite")
    digits = bool(photo.get("digits", False))
    if digits and tuple(int(v) for v in input_shape) != DIGIT_SHAPE:
        raise ValueError(f"photo digits=True needs MNIST-style (1, 28, 28) inputs, not {tuple(input_shape)}")
    return {"mean": mean, "std": std, "digits": digits}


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


def _rgb(image) -> np.ndarray:
    a = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image)
    if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
        raise ValueError("image must be a PIL image or an (height, width, 3) uint8 array")
    return a


def prepare_photo(image, input_shape, mean, std, digits: bool = False, camera: bool = False) -> np.ndarray:
    """A photo as the phone gives it to the model: (C, H, W) float32.

    image: a PIL image or an (height, width, 3) uint8 RGB array. input_shape: (C, H, W) with C = 1 or 3.
    The centre of the photo with the input's aspect ratio is cut out, each input pixel is the average
    (rounded down) of its box of photo pixels, grey for one channel, then (pixel / 255 - mean) / std.

    digits=True (models made with photo=dict(..., digits=True)): the picture is made into an
    MNIST-style digit first (see `prepare_digit`); camera=True for a camera snapshot, whose centre
    square is used (photos bigger than 800x600 are treated the same, as on the phone). Raises
    ValueError when no digit is found.
    """
    a = _rgb(image)
    s = photo_settings({"mean": mean, "std": std, "digits": digits}, input_shape)
    if digits:
        d = prepare_digit(a, camera=camera)
        if d is None:
            raise ValueError("no digit found in the picture")
        mul = F(1) / F(s["std"][0])
        add = F(s["mean"][0]) / F(s["std"][0])
        return (d * mul - add).astype(np.float32).reshape(DIGIT_SHAPE)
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


# ------------------------------------------------------------------ digit models (Digits.java)

def center_square(w: int, h: int, frac=CAMERA_CROP) -> tuple[int, int, int]:
    """The centre square of a w x h picture covering frac of its shorter side: (x, y, side)."""
    side = max(1, int(F(min(w, h)) * F(frac)))
    return (w - side) // 2, (h - side) // 2, side


def shrink_grey(rgb: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    """Digits.Shrinker: a grey copy shrunk by a whole factor k (averaging k x k blocks) so that its
    longer side is at most max_side; (h, w) uint8."""
    src_h, src_w = rgb.shape[:2]
    k = max(1, (max(src_w, src_h) + max_side - 1) // max_side)
    w, h = max(1, src_w // k), max(1, src_h // k)
    p = rgb[:h * k, :w * k].astype(np.int64)
    lum = (p[..., 0] * 77 + p[..., 1] * 150 + p[..., 2] * 29) >> 8
    return (lum.reshape(h, k, w, k).sum(axis=(1, 3)) // (k * k)).astype(np.uint8)


def prepare_digit(image, camera: bool = False) -> np.ndarray | None:
    """A picture of a handwritten digit as the phone makes it for a digit model: 784 float32 values
    in [0, 1] (white digit on black, as MNIST), or None when no digit is found.

    The centre square is used for camera snapshots (camera=True) and photos bigger than 800x600; the
    picture is shrunk to a grey copy of at most 240 pixels, then: inverted if the paper is light, the
    lighting evened out, the digit's blobs found (Otsu threshold), thin strokes thickened, fitted into
    20x20 and centred by its centre of mass in 28x28.
    """
    a = _rgb(image)
    h, w = a.shape[:2]
    if camera or w * h > BIG_PHOTO:
        x0, y0, side = center_square(w, h)
        a = a[y0:y0 + side, x0:x0 + side]
    return to_mnist(shrink_grey(a))


def _percentile(hist, total, pct) -> int:
    acc = 0
    for c, n in enumerate(hist):
        acc += int(n)
        if acc * 100 >= total * pct:
            return c
    return len(hist) - 1


def _otsu(hist, total) -> int:
    sum_all = 0.0
    for i in range(256):
        sum_all += float(i) * int(hist[i])
    sum_b, best_var, w_b, best = 0.0, -1.0, 0, 127
    for t in range(256):
        w_b += int(hist[t])
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += float(t) * int(hist[t])
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        between = float(w_b) * w_f * (m_b - m_f) * (m_b - m_f)
        if between > best_var:
            best_var, best = between, t
    return best


def _flatten(v: np.ndarray) -> np.ndarray:
    """Digits.flatten: subtracts a smooth estimate of the local paper level (int array, (h, w))."""
    h, w = v.shape
    b = max(4, max(w, h) // 12)
    gw, gh = (w + b - 1) // b, (h + b - 1) // b
    pad = np.full((gh * b, gw * b), 255, np.int64)
    pad[:h, :w] = v
    block_min = pad.reshape(gh, b, gw, b).min(axis=(1, 3))
    nb = np.full((gh + 2, gw + 2), 255, np.int64)
    nb[1:-1, 1:-1] = block_min
    bg = np.min([nb[1 + dy:gh + 1 + dy, 1 + dx:gw + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)

    def axis(n, g):
        f = (np.arange(n, dtype=np.float32) + F(0.5)) / F(b) - F(0.5)
        i0 = np.clip(np.floor(f).astype(np.int64), 0, g - 1)
        i1 = np.minimum(i0 + 1, g - 1)
        af = np.clip(f - i0.astype(np.float32), F(0), F(1)).astype(np.float32)
        return i0, i1, af

    y0, y1, ay = axis(h, gh)
    x0, x1, ax = axis(w, gw)
    bgf = bg.astype(np.float32)
    one = F(1)
    axr, ayc = ax[None, :], ay[:, None]
    top = bgf[y0][:, x0] * (one - axr) + bgf[y0][:, x1] * axr
    bot = bgf[y1][:, x0] * (one - axr) + bgf[y1][:, x1] * axr
    level = (top * (one - ayc) + bot * ayc).astype(np.float32)
    out = v - level.astype(np.int64)            # (int) truncation: the level is never negative
    return np.maximum(out, 0)


def _digit_box(v: np.ndarray, t: int):
    """Digits.digitBox: the digit's blobs (pixels brighter than t, gaps of a few pixels bridged).
    Returns (kept mask, minX, minY, maxX, maxY, ink reference) or None."""
    h, w = v.shape
    gap = max(1, max(w, h) // 80)
    ink = v > t
    labels = np.zeros((h, w), np.int64)
    area, bx0, by0, bx1, by1, edge = [], [], [], [], [], []
    ys, xs = np.nonzero(ink)                    # raster order, as the Java scan
    for sy, sx in zip(ys.tolist(), xs.tolist()):
        if labels[sy, sx]:
            continue
        idx = len(area) + 1
        labels[sy, sx] = idx
        q = deque([(sy, sx)])
        n, mnx, mny, mxx, mxy, e = 0, w, h, -1, -1, False
        while q:
            py, px = q.pop()
            n += 1
            mnx, mxx, mny, mxy = min(mnx, px), max(mxx, px), min(mny, py), max(mxy, py)
            if px == 0 or py == 0 or px == w - 1 or py == h - 1:
                e = True
            ya, yb, xa, xb = max(0, py - gap), min(h, py + gap + 1), max(0, px - gap), min(w, px + gap + 1)
            win = ink[ya:yb, xa:xb] & (labels[ya:yb, xa:xb] == 0)
            if win.any():
                ny, nx = np.nonzero(win)
                labels[ya + ny, xa + nx] = idx
                q.extend(zip((ya + ny).tolist(), (xa + nx).tolist()))
        area.append(n); bx0.append(mnx); by0.append(mny); bx1.append(mxx); by1.append(mxy); edge.append(e)
    count = len(area)
    any_inside = any(not e for e in edge)
    main = -1
    for i in range(count):
        if (not any_inside or not edge[i]) and (main < 0 or area[i] > area[main]):
            main = i
    if main < 0 or area[main] < 12:
        return None
    size = max(bx1[main] - bx0[main], by1[main] - by0[main]) + 1
    reach = size // 2
    keep = []
    for i in range(count):
        near = (bx1[i] >= bx0[main] - reach and bx0[i] <= bx1[main] + reach
                and by1[i] >= by0[main] - reach and by0[i] <= by1[main] + reach)
        keep.append(i == main or ((not any_inside or not edge[i]) and near and area[i] * 10 >= area[main]))
    kept_ids = np.array([i + 1 for i in range(count) if keep[i]])
    kept = np.isin(labels, kept_ids)
    kys, kxs = np.nonzero(kept)
    min_x, max_x, min_y, max_y = int(kxs.min()), int(kxs.max()), int(kys.min()), int(kys.max())
    ink_hist = np.bincount(v[kept], minlength=256)
    ink_count = int(kept.sum())
    ref, acc = 255, 0
    for c in range(255, -1, -1):
        acc += int(ink_hist[c])
        if acc * 10 >= ink_count:
            ref = c
            break
    return kept, min_x, min_y, max_x, max_y, ref


def _thicken_radius(kept, x0, y0, bw, bh) -> int:
    """Digits.thickenRadius: how many pixels to thicken pen strokes by (MNIST strokes are thick)."""
    h, w = kept.shape
    k = kept[y0:y0 + bh, x0:x0 + bw]
    area = int(k.sum())
    pad = np.ones((h + 2, w + 2), bool)          # outside the picture counts as "not kept" (never reached)
    pad[1:-1, 1:-1] = kept
    left = ~pad[1 + y0:1 + y0 + bh, x0:x0 + bw]
    right = ~pad[1 + y0:1 + y0 + bh, 2 + x0:2 + x0 + bw]
    up = ~pad[y0:y0 + bh, 1 + x0:1 + x0 + bw]
    down = ~pad[2 + y0:2 + y0 + bh, 1 + x0:1 + x0 + bw]
    frame = np.zeros((bh, bw), bool)
    frame[0, :] = frame[-1, :] = frame[:, 0] = frame[:, -1] = True
    border = int((k & (frame | left | right | up | down)).sum())
    if border == 0:
        return 0
    width = (F(2) * F(area)) / F(border)
    target = F(0.12) * F(max(bw, bh))
    if width >= F(0.75) * target:
        return 0
    return int((target - width) / F(2) + F(0.5))


def _dilate(img: np.ndarray, r: int) -> np.ndarray:
    """Max filter with a (2r+1) x (2r+1) square, row then column (values are never negative)."""
    def run(a):
        out = np.zeros_like(a)
        n = a.shape[1]
        for d in range(-r, r + 1):
            lo, hi = max(0, -d), min(n, n - d)
            out[:, lo:hi] = np.maximum(out[:, lo:hi], a[:, lo + d:hi + d])
        return out
    return run(run(img).T).T


def _resample_rows(src: np.ndarray, m: int) -> np.ndarray:
    """Digits.resample on every row of src (rows, n) at once, with Java's float32 order of operations."""
    rows, n = src.shape
    dst = np.zeros((rows, m), np.float32)
    if m < n:
        step = F(n) / F(m)
        for i in range(m):
            a = F(i) * step
            b = a + step
            total = np.zeros(rows, np.float32)
            s = int(a)
            while s < n and F(s) < b:
                lo, hi = max(a, F(s)), min(b, F(s + 1))
                total = (total + src[:, s] * (hi - lo)).astype(np.float32)
                s += 1
            dst[:, i] = total / step
    else:
        for i in range(m):
            pos = (F(i) + F(0.5)) * F(n) / F(m) - F(0.5)
            if pos < 0:
                pos = F(0)
            s = int(pos)
            if s >= n - 1:
                dst[:, i] = src[:, n - 1]
            else:
                f = pos - F(s)
                dst[:, i] = src[:, s] * (F(1) - f) + src[:, s + 1] * f
    return dst


def to_mnist(grey: np.ndarray) -> np.ndarray | None:
    """Digits.toMnist on an (h, w) uint8 grey picture: 784 float32 values in [0, 1], or None."""
    v = grey.astype(np.int64)
    h, w = v.shape
    n = w * h
    # 1. White digit on black: invert when the ink is darker than the paper.
    hist = np.bincount(v.ravel(), minlength=256)
    median = _percentile(hist, n, 50) if n else 0
    cs = np.arange(256)
    above = int(((cs - median) * hist)[cs > median].sum())
    below = int(((median - cs) * hist)[cs <= median].sum())
    if below > above:
        v = 255 - v
    # 2. Even out the lighting.
    v = _flatten(v)
    # 3. Threshold, then the digit's blobs.
    hist = np.bincount(v.ravel(), minlength=256)
    max_v = int(v.max())
    if max_v < 30:
        return None
    med = _percentile(hist, n, 50)
    dev = np.zeros(256, np.int64)
    np.add.at(dev, np.abs(cs - med), hist)
    noise = med + 8 * max(1, _percentile(dev, n, 50))
    t = max(max(_otsu(hist, n), max_v // 4), min(noise, max_v // 2))
    found = _digit_box(v, t)
    if found is None:
        return None
    kept, min_x, min_y, max_x, max_y, ref = found
    bw0, bh0 = max_x - min_x + 1, max_y - min_y + 1
    r = _thicken_radius(kept, min_x, min_y, bw0, bh0)
    bw, bh = bw0 + 2 * r, bh0 + 2 * r
    crop = np.zeros((bh, bw), np.float32)
    box = v[min_y:min_y + bh0, min_x:min_x + bw0].astype(np.float32) / F(max(1, ref))
    crop[r:r + bh0, r:r + bw0] = np.where(kept[min_y:min_y + bh0, min_x:min_x + bw0], np.minimum(box, F(1)), F(0))
    if r > 0:
        crop = _dilate(crop, r)
    # 4. Fit into 20x20, keeping the aspect ratio.
    scale = F(20) / F(max(bw, bh))
    tw = max(1, min(20, int(F(bw) * scale + F(0.5))))
    th = max(1, min(20, int(F(bh) * scale + F(0.5))))
    small = _resample_rows(_resample_rows(crop, tw).T.copy(), th).T
    top = float(small.max())
    if top > 0:
        small = (small / F(top)).astype(np.float32)
    # 5. Centre of mass to the middle of 28x28 (float32 sums in Java's order).
    mass, mx, my = F(0), F(0), F(0)
    for y in range(th):
        for x in range(tw):
            p = small[y, x]
            mass = F(mass + p)
            mx = F(mx + p * (F(x) + F(0.5)))
            my = F(my + p * (F(y) + F(0.5)))
    if mass <= 0:
        return None
    ox = int(np.floor(F(14.5) - mx / mass))
    oy = int(np.floor(F(14.5) - my / mass))
    out = np.zeros((28, 28), np.float32)
    for y in range(th):
        ty = y + oy
        if not 0 <= ty < 28:
            continue
        for x in range(tw):
            tx = x + ox
            if 0 <= tx < 28:
                out[ty, tx] = small[y, x]
    return out.reshape(-1)
