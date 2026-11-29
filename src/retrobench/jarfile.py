"""Builds the MIDlet .jar (prebuilt runtime classes + data files) and its .jad descriptor."""

from __future__ import annotations

import re
import zipfile
from importlib import resources
from pathlib import Path

from ._version import __version__

MIDLET_CLASS = "rb.BenchMIDlet"
ICON = "rb/icon.png"           # the retrobench logo (scripts/make_icon.py)


def runtime_dir(kind: str = "phone") -> Path:
    """Folder of the prebuilt classes shipped with the package ('phone' or 'desktop')."""
    return Path(str(resources.files("retrobench") / "_runtime" / kind))


def midlet_name(name: str) -> str:
    """Manifest-safe MIDlet name: letters, digits, space, - and _, at most 32 characters."""
    clean = re.sub(r"[^A-Za-z0-9 _-]", "_", name).strip() or "model"
    return clean[:32]


def manifest(name: str) -> str:
    lines = [
        "Manifest-Version: 1.0",
        f"MIDlet-1: {name}, /{ICON}, {MIDLET_CLASS}",
        f"MIDlet-Icon: /{ICON}",
        f"MIDlet-Name: {name}",
        "MIDlet-Vendor: retrobench",
        "MIDlet-Version: 1.0.0",
        "MIDlet-Description: retrobench benchmark",
        "MicroEdition-Configuration: CLDC-1.1",
        "MicroEdition-Profile: MIDP-2.0",
        f"Created-By: retrobench {__version__}",
    ]
    return "\r\n".join(lines) + "\r\n\r\n"


def build_jar(path: Path, name: str, files: dict[str, bytes]) -> int:
    """Writes the jar; returns its size in bytes."""
    classes = sorted(p for p in runtime_dir("phone").rglob("*.class"))
    if not classes:
        raise RuntimeError("retrobench runtime classes are missing from the installation")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        # The manifest must come first for some phones.
        z.writestr(zipfile.ZipInfo("META-INF/MANIFEST.MF", date_time=(2020, 1, 1, 0, 0, 0)),
                   manifest(name), compress_type=zipfile.ZIP_DEFLATED)
        base = runtime_dir("phone")
        for c in classes:
            info = zipfile.ZipInfo(c.relative_to(base).as_posix(), date_time=(2020, 1, 1, 0, 0, 0))
            z.writestr(info, c.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        icon = base.parent / "icon.png"
        z.writestr(zipfile.ZipInfo(ICON, date_time=(2020, 1, 1, 0, 0, 0)), icon.read_bytes(),
                   compress_type=zipfile.ZIP_STORED)          # PNG is already compressed
        for arc, data in files.items():
            z.writestr(zipfile.ZipInfo(arc, date_time=(2020, 1, 1, 0, 0, 0)), data,
                       compress_type=zipfile.ZIP_DEFLATED)
    return path.stat().st_size


def build_jad(path: Path, name: str, jar_name: str, jar_size: int):
    text = manifest(name).replace("Manifest-Version: 1.0\r\n", "").rstrip("\r\n")
    text += f"\r\nMIDlet-Jar-URL: {jar_name}\r\nMIDlet-Jar-Size: {jar_size}\r\n"
    path.write_text(text, encoding="utf-8", newline="")
