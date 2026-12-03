"""Try it: the phone's photo preprocessing (java/phone/kp/Photo.java) and keypadml.prepare_photo."""

import io
import struct
import subprocess
import zipfile

import numpy as np
import pytest
import torch
import torch.nn as nn

import keypadml
from keypadml.jarfile import runtime_dir
from keypadml.photo import crop_box, photo_settings, prepare_digit, prepare_photo
from keypadml.runner import find_java

from .conftest import needs_java

PIL = pytest.importorskip("PIL.Image")
IMAGENET = dict(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def java_prepare(tmp_path, img, shape, mean, std):
    h_src, w_src, _ = img.shape
    c, h, w = shape
    argb = (0xFF << 24) | (img[..., 0].astype(np.int64) << 16) | (img[..., 1].astype(np.int64) << 8) | img[..., 2]
    data = struct.pack(">5i", w_src, h_src, c, h, w) + np.asarray(mean, ">f4").tobytes() + np.asarray(std, ">f4").tobytes()
    data += argb.astype(np.uint32).astype(">u4").tobytes()
    (tmp_path / "in.bin").write_bytes(data)
    subprocess.run([find_java(), "-cp", str(runtime_dir("phone")) + ":" + str(runtime_dir("desktop")),
                    "kp.desktop.PhotoRun", "prepare", str(tmp_path / "in.bin"), str(tmp_path / "out.bin")], check=True)
    return np.frombuffer((tmp_path / "out.bin").read_bytes(), ">f4").reshape(shape)


def java_size(path):
    out = subprocess.run([find_java(), "-cp", str(runtime_dir("phone")) + ":" + str(runtime_dir("desktop")),
                          "kp.desktop.PhotoRun", "size", str(path)], check=True, capture_output=True, text=True)
    return out.stdout.split()


@needs_java
@pytest.mark.parametrize("src, shape", [
    ((120, 160), (3, 96, 96)),      # portrait snapshot, shrunk
    ((240, 320), (3, 304, 304)),    # enlarged
    ((37, 53), (3, 32, 32)),        # odd sizes
    ((50, 40), (3, 20, 30)),        # non-square input, wider than the photo
    ((64, 64), (1, 28, 28)),        # grey
    ((7, 300), (3, 16, 16)),        # very thin photo
])
def test_java_and_python_prepare_identical_inputs(tmp_path, src, shape):
    rng = np.random.default_rng(sum(src) + sum(shape))
    img = rng.integers(0, 256, size=(*src, 3), dtype=np.uint8)
    mean, std = (IMAGENET["mean"], IMAGENET["std"]) if shape[0] == 3 else ([0.1307], [0.3081])
    py = prepare_photo(img, shape, mean, std)
    jv = java_prepare(tmp_path, img, shape, mean, std)
    assert py.dtype == np.float32 and py.shape == tuple(shape)
    np.testing.assert_array_equal(py, jv)          # bit for bit


def test_prepare_averages_boxes_and_normalises():
    img = np.zeros((4, 4, 3), np.uint8)
    img[:2, :2] = 255                              # top-left quarter white
    img[0, 0] = (0, 0, 0)                          # one black pixel in it: average 191.25 -> 191
    x = prepare_photo(img, (3, 2, 2), [0.5] * 3, [0.5] * 3)
    np.testing.assert_allclose(x[:, 0, 0], (191 / 255 - 0.5) / 0.5, rtol=1e-6)
    np.testing.assert_allclose(x[:, 1, 1], -1.0)


def test_crop_box_keeps_the_centre_with_the_input_aspect():
    assert crop_box(160, 120, 96, 96) == (20, 0, 120, 120)
    assert crop_box(120, 160, 96, 96) == (0, 20, 120, 120)
    assert crop_box(100, 100, 10, 20) == (0, 25, 100, 50)


def test_photo_settings_checked():
    assert photo_settings(None, (3, 8, 8)) is None
    assert photo_settings(dict(mean=0.5, std=0.25), (3, 8, 8)) == {"mean": [0.5] * 3, "std": [0.25] * 3,
                                                                   "digits": False}
    assert photo_settings(dict(mean=0, std=1, digits=True), (1, 28, 28))["digits"] is True
    with pytest.raises(ValueError, match="digits=True needs"):
        photo_settings(dict(mean=0, std=1, digits=True), (3, 28, 28))
    with pytest.raises(ValueError, match="digits=True needs"):
        photo_settings(dict(mean=0, std=1, digits=True), (1, 32, 32))
    with pytest.raises(ValueError, match="unknown keys"):
        photo_settings(dict(mean=0, std=1, digit=True), (1, 28, 28))
    with pytest.raises(ValueError, match="image inputs"):
        photo_settings(IMAGENET, (10,))
    with pytest.raises(ValueError, match="image inputs"):
        photo_settings(IMAGENET, (2, 8, 8))
    with pytest.raises(ValueError, match="std"):
        photo_settings(dict(mean=0, std=0), (1, 8, 8))
    with pytest.raises(ValueError, match="1 or 3 values"):
        photo_settings(dict(mean=[0.5, 0.5], std=[0.2, 0.2]), (3, 8, 8))
    with pytest.raises(ValueError, match="dict"):
        photo_settings((0.5, 0.5), (1, 8, 8))


@needs_java
@pytest.mark.parametrize("fmt, kw", [("JPEG", {}), ("JPEG", {"progressive": True}), ("PNG", {}),
                                     ("JPEG", {"exif": b"Exif\x00\x00" + b"\x00" * 3000})])
def test_photo_size_read_from_the_header(tmp_path, fmt, kw):
    p = tmp_path / f"p.{fmt.lower()}"
    PIL.new("RGB", (641, 479), (10, 200, 30)).save(p, fmt, **kw)
    assert java_size(p) == ["641", "479"]


@needs_java
def test_photo_size_rejects_other_files(tmp_path):
    p = tmp_path / "x.gif"
    PIL.new("RGB", (5, 5)).save(p, "GIF")
    assert java_size(p) == ["none"]


def test_export_writes_photo_settings(tmp_path):
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 2))
    res = keypadml.export(model, torch.randn(2, 3, 16, 16), out_dir=tmp_path, name="t", photo=IMAGENET)
    with zipfile.ZipFile(res.jar) as z:
        cfg = z.read("bench.cfg").decode()
        assert "kp/TryIt.class" in z.namelist() and "kp/Photo.class" in z.namelist()
    vals = dict(line.split("=", 1) for line in cfg.splitlines())
    assert np.array_equal(np.float32(vals["photo_mean"].split(",")), np.float32(IMAGENET["mean"]))
    assert np.array_equal(np.float32(vals["photo_std"].split(",")), np.float32(IMAGENET["std"]))
    assert res.info["photo"] == {"mean": IMAGENET["mean"], "std": IMAGENET["std"], "digits": False}
    assert "photo_digits" not in vals
    res2 = keypadml.export(model, torch.randn(2, 3, 16, 16), out_dir=tmp_path / "b", name="t")
    with zipfile.ZipFile(res2.jar) as z:
        assert "photo_" not in z.read("bench.cfg").decode()
    assert res2.info["photo"] is None


def test_prepare_photo_accepts_pil_images():
    im = PIL.new("RGB", (30, 20), (255, 0, 0))
    x = prepare_photo(im, (3, 10, 10), [0, 0, 0], [1, 1, 1])
    np.testing.assert_allclose(x[0], 1.0)
    np.testing.assert_allclose(x[1:], 0.0)
    assert keypadml.prepare_photo is prepare_photo


def test_report_explains_try_it_logs(tmp_path):
    from keypadml.report import ResultsFormatError
    f = tmp_path / "kp_x_try_1.json"
    f.write_text('{"format": "keypadml-tryit", "version": 1}')
    with pytest.raises(ResultsFormatError, match="Try it log"):
        keypadml.report(f)


# ---------------------------------------------------------------- the phone's own JPEG decoder (kp.Jpeg)

def _photo_like(w, h, seed=0):
    """A smooth picture with edges and some texture, like a photo (JPEG errors stay small)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([128 + 90 * np.sin(x / 37 + c) * np.cos(y / 23 - c) for c in range(3)], -1)
    img[h // 4:h // 2, w // 3:w // 2] = (220, 40, 30)                          # a red box
    img += rng.normal(0, 4, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def java_jpeg(path, scale, tmp_path):
    out = tmp_path / "dec.bin"
    r = subprocess.run([find_java(), "-cp", str(runtime_dir("phone")) + ":" + str(runtime_dir("desktop")),
                        "kp.desktop.PhotoRun", "jpeg", str(path), str(scale), str(out)],
                       check=True, capture_output=True, text=True)
    if r.stdout.startswith("refused"):
        return r.stdout.strip()
    b = out.read_bytes()
    w, h = struct.unpack(">ii", b[:8])
    return np.frombuffer(b[8:], np.uint8).reshape(h, w, 3)


def _box(a, s):
    """Each s x s block's mean (blocks cut at the edge are averaged over what is there)."""
    h, w, _ = a.shape
    H, W = -(-h // s), -(-w // s)
    out = np.zeros((H, W, 3))
    for by in range(H):
        for bx in range(W):
            out[by, bx] = a[by * s:(by + 1) * s, bx * s:(bx + 1) * s].reshape(-1, 3).mean(0)
    return out


@needs_java
@pytest.mark.parametrize("mode, subsampling, size", [
    ("RGB", 0, (96, 64)),          # 4:4:4
    ("RGB", 1, (100, 72)),         # 4:2:2
    ("RGB", 2, (333, 251)),        # 4:2:0, sizes not whole blocks
    ("L", 0, (77, 45)),            # grey
])
def test_jpeg_decoder_matches_libjpeg(tmp_path, mode, subsampling, size):
    img = PIL.fromarray(_photo_like(*size)).convert(mode)
    p = tmp_path / "p.jpg"
    img.save(p, quality=90, subsampling=subsampling)
    ref = np.asarray(PIL.open(p).convert("RGB")).astype(int)
    full = java_jpeg(p, 1, tmp_path).astype(int)
    assert full.shape == ref.shape
    d = np.abs(full - ref)
    # libjpeg smooths the colour when it enlarges subsampled chroma ("fancy upsampling"), kp.Jpeg repeats it
    assert d.mean() < (0.6 if subsampling == 0 else 2.0) and np.percentile(d, 99) <= (2 if subsampling == 0 else 12)
    for s in (2, 4, 8):
        small = java_jpeg(p, s, tmp_path).astype(int)
        box = _box(ref, s)
        assert small.shape == box.shape
        # Grey and 4:4:4: as close to the true block averages as libjpeg's own scaled decoding (< 1 level).
        # Half-resolution colour (4:2:2, 4:2:0) is repeated over its pixels, not blended: a few levels more.
        assert np.abs(small - box).mean() < (1.0 if subsampling == 0 else 6.0), s


@needs_java
def test_jpeg_decoder_restart_markers(tmp_path):
    p, q = tmp_path / "r.jpg", tmp_path / "plain.jpg"
    img = PIL.fromarray(_photo_like(200, 120, 3))
    img.save(p, quality=85, restart_marker_blocks=3)
    img.save(q, quality=85)
    assert b"\xff\xd0" in p.read_bytes()
    np.testing.assert_array_equal(java_jpeg(p, 1, tmp_path), java_jpeg(q, 1, tmp_path))


@needs_java
def test_jpeg_decoder_refuses_progressive(tmp_path):
    p = tmp_path / "prog.jpg"
    PIL.fromarray(_photo_like(64, 64)).save(p, progressive=True)
    assert "progressive" in java_jpeg(p, 8, tmp_path)


def _with_exif_thumbnail(photo: bytes, thumb: bytes, little_endian=True) -> bytes:
    """photo with an APP1 EXIF segment whose IFD1 points at thumb (as phone cameras write it)."""
    e = "<" if little_endian else ">"
    ifd0 = struct.pack(e + "H", 0) + struct.pack(e + "I", 14)                 # no entries; IFD1 at 14
    ifd1_entries = [(0x0103, 3, 1, 6), (0x0201, 4, 1, 0), (0x0202, 4, 1, len(thumb))]
    ifd1_size = 2 + 12 * len(ifd1_entries) + 4
    off = 14 + ifd1_size
    ifd1 = struct.pack(e + "H", len(ifd1_entries))
    for tag, typ, cnt, val in ifd1_entries:
        val = off if tag == 0x0201 else val
        ifd1 += struct.pack(e + "HHI", tag, typ, cnt) + (struct.pack(e + "HH", val, 0) if typ == 3 else struct.pack(e + "I", val))
    ifd1 += struct.pack(e + "I", 0)
    tiff = (b"II*\x00" if little_endian else b"MM\x00*") + struct.pack(e + "I", 8) + ifd0 + ifd1 + thumb
    seg = b"Exif\x00\x00" + tiff
    return photo[:2] + b"\xff\xe1" + struct.pack(">H", len(seg) + 2) + seg + photo[2:]


def java_info(path, thumb_out=None):
    """The decoder's one-pass header read (as on the phone): [w, h, thumbnail bytes or "none", "ok" or problem...]."""
    args = [str(path)] + ([str(thumb_out)] if thumb_out else [])
    return subprocess.run([find_java(), "-cp", str(runtime_dir("phone")) + ":" + str(runtime_dir("desktop")),
                           "kp.desktop.PhotoRun", "info", *args], check=True, capture_output=True, text=True).stdout.split()


@needs_java
@pytest.mark.parametrize("little_endian", [True, False])
def test_exif_thumbnail_found(tmp_path, little_endian):
    big, small = io.BytesIO(), io.BytesIO()
    PIL.fromarray(_photo_like(640, 480)).save(big, "JPEG")
    PIL.fromarray(_photo_like(160, 120)).save(small, "JPEG")
    p = tmp_path / "cam.jpg"
    p.write_bytes(_with_exif_thumbnail(big.getvalue(), small.getvalue(), little_endian))
    assert PIL.open(p).size == (640, 480)                                    # still a valid photo
    out = tmp_path / "t.jpg"
    assert java_info(p, out) == ["640", "480", str(len(small.getvalue())), "ok"]
    assert out.read_bytes() == small.getvalue()


@needs_java
def test_no_exif_thumbnail(tmp_path):
    p = tmp_path / "plain.jpg"
    PIL.fromarray(_photo_like(64, 48)).save(p)
    assert java_info(p) == ["64", "48", "none", "ok"]


@needs_java
def test_decoder_header_gives_size_and_thumbnail_even_when_it_cannot_decode(tmp_path):
    small = io.BytesIO()
    PIL.fromarray(_photo_like(160, 120)).save(small, "JPEG")
    for progressive in (False, True):
        big = io.BytesIO()
        PIL.fromarray(_photo_like(800, 600)).save(big, "JPEG", progressive=progressive)
        p = tmp_path / f"cam{progressive}.jpg"
        p.write_bytes(_with_exif_thumbnail(big.getvalue(), small.getvalue()))
        w, h, thumb, *problem = java_info(p)
        assert (w, h, thumb) == ("800", "600", str(len(small.getvalue())))
        assert (problem[0] == "progressive") if progressive else (problem == ["ok"])


# ------------------------------------------------------------------ digit models (Digits.java)

def java_digits(tmp_path, img, crop):
    h_src, w_src, _ = img.shape
    argb = (0xFF << 24) | (img[..., 0].astype(np.int64) << 16) | (img[..., 1].astype(np.int64) << 8) | img[..., 2]
    data = struct.pack(">3i", w_src, h_src, int(crop)) + argb.astype(np.uint32).astype(">u4").tobytes()
    (tmp_path / "din.bin").write_bytes(data)
    subprocess.run([find_java(), "-cp", str(runtime_dir("phone")) + ":" + str(runtime_dir("desktop")),
                    "kp.desktop.PhotoRun", "digits", str(tmp_path / "din.bin"), str(tmp_path / "dout.bin")], check=True)
    out = (tmp_path / "dout.bin").read_bytes()
    if struct.unpack(">i", out[:4])[0] == 0:
        return None
    return np.frombuffer(out[4:], ">f4").astype(np.float32)


def _digit_photo(w, h, shape="7", pen=6, paper=200, ink=60, light=30, seed=0):
    """A photo-like picture of a handwritten digit: strokes on paper, uneven light and noise."""
    from PIL import ImageDraw
    rng = np.random.default_rng(seed)
    im = PIL.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    cx, cy, s = w // 2, h // 2, min(w, h) // 4
    if shape == "7":
        d.line([(cx - s, cy - s), (cx + s, cy - s), (cx - s // 3, cy + s)], fill=255, width=pen)
    elif shape == "0":
        d.ellipse([cx - s * 2 // 3, cy - s, cx + s * 2 // 3, cy + s], outline=255, width=pen)
    elif shape == "1":
        d.line([(cx - s // 3, cy - s * 2 // 3), (cx, cy - s), (cx, cy + s)], fill=255, width=pen)
    elif shape == "4":
        d.line([(cx + s // 3, cy + s), (cx + s // 3, cy - s), (cx - s, cy + s // 4), (cx + s * 2 // 3, cy + s // 4)],
               fill=255, width=pen)
    mask = np.asarray(im, np.float32) / 255
    grad = np.linspace(-light, light, w, dtype=np.float32)[None, :]
    grey = paper + grad - (paper + grad - ink) * mask + rng.normal(0, 5, mask.shape)
    g = np.clip(grey, 0, 255).astype(np.uint8)
    return np.stack([g, g, np.clip(g.astype(int) - 8, 0, 255).astype(np.uint8)], -1)


@needs_java
@pytest.mark.parametrize("size, kw, crop", [
    ((160, 120), dict(shape="7", pen=3), True),                 # small camera snapshot, thin pen
    ((640, 480), dict(shape="0", pen=6), True),                 # big snapshot: shrunk by 3
    ((320, 240), dict(shape="1", pen=10, light=60), True),      # thick marker, strong light gradient
    ((300, 300), dict(shape="4", pen=4), False),                # a whole photo
    ((200, 260), dict(shape="7", paper=40, ink=220), False),    # chalk on a blackboard: no inversion
    ((97, 61), dict(shape="0", pen=2, paper=150, ink=90), True),  # odd size, low contrast
])
def test_digits_java_and_python_identical(tmp_path, size, kw, crop):
    img = _digit_photo(*size, seed=sum(size), **kw)
    py = prepare_digit(img, camera=crop)
    jv = java_digits(tmp_path, img, crop)
    assert py is not None and jv is not None
    np.testing.assert_array_equal(py, jv)          # bit for bit
    a = py.reshape(28, 28)
    ys, xs = np.nonzero(a > 0.5)
    assert a.max() == 1 and a.min() == 0           # white digit on black, as MNIST
    assert 9 <= ys.mean() <= 19 and 9 <= xs.mean() <= 19
    assert max(np.ptp(ys), np.ptp(xs)) <= 20       # fitted into 20 x 20


@needs_java
def test_digits_none_found_on_a_blank_page(tmp_path):
    img = np.full((120, 160, 3), 190, np.uint8)
    assert prepare_digit(img, camera=True) is None
    assert java_digits(tmp_path, img, True) is None
    with pytest.raises(ValueError, match="no digit"):
        prepare_photo(img, (1, 28, 28), [0.0], [1.0], digits=True, camera=True)


def test_prepare_photo_digits_normalises():
    img = _digit_photo(160, 120, shape="1", pen=6, seed=3)
    d = prepare_digit(img, camera=True)
    x = prepare_photo(img, (1, 28, 28), [0.1307], [0.3081], digits=True, camera=True)
    assert x.shape == (1, 28, 28) and x.dtype == np.float32
    mul = np.float32(1) / np.float32(0.3081)
    add = np.float32(0.1307) / np.float32(0.3081)
    np.testing.assert_array_equal(x.reshape(-1), d * mul - add)
    big = _digit_photo(1000, 800, shape="1", pen=12, seed=3)    # bigger than 800x600: centre square, as the phone
    np.testing.assert_array_equal(prepare_digit(big), prepare_digit(big, camera=True))


@needs_java
def test_export_writes_digit_setting(tmp_path):
    model = nn.Sequential(nn.Conv2d(1, 4, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(4, 10))
    res = keypadml.export(model, torch.rand(2, 1, 28, 28), out_dir=tmp_path, name="d",
                          photo=dict(mean=[0.0], std=[1.0], digits=True))
    with zipfile.ZipFile(res.jar) as z:
        cfg = z.read("bench.cfg").decode()
        names = z.namelist()
    assert "photo_digits=1" in cfg.splitlines()
    assert "kp/Digits.class" in names and "kp/AnswerCanvas.class" in names
    assert res.info["photo"]["digits"] is True
