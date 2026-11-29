"""Running a benchmark jar off the phone: on a desktop JVM (verify) or in MicroEmulator (emulate)."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import tempfile
import zipfile
import zlib
from pathlib import Path

from . import _tools
from .jarfile import MIDLET_CLASS, runtime_dir
from .report import Report


class JavaNotFoundError(Exception):
    pass


def find_java(java: str | None = None) -> str:
    """java executable: argument, $RETROBENCH_JAVA, $JAVA_HOME/bin/java, or `java` on the PATH."""
    for c in (java, os.environ.get("RETROBENCH_JAVA"),
              os.path.join(os.environ["JAVA_HOME"], "bin", "java") if os.environ.get("JAVA_HOME") else None,
              shutil.which("java")):
        if c and (os.path.isfile(c) or shutil.which(c)):
            return c
    raise JavaNotFoundError("Java (version 8 or newer) is needed for this step: install it, or set "
                            "RETROBENCH_JAVA to the java executable")


def _export_dir(export) -> tuple[Path, Path]:
    """Accepts an ExportResult, an export folder, or a .jar path. Returns (folder, jar)."""
    if hasattr(export, "jar"):
        return Path(export.out_dir), Path(export.jar)
    p = Path(export)
    if p.suffix == ".jar":
        return p.parent, p
    info = json.loads((p / "export.json").read_text())
    return p, p / info["jar"]


def verify(export, java: str | None = None, timeout: float | None = None) -> Report:
    """Runs the jar's model with the phone's own Java code on this computer and compares it with
    the reference. Catches export problems before you go to the phone (timings are the PC's)."""
    folder, jar = _export_dir(export)
    out = folder / "desktop_results.json"
    cp = os.pathsep.join([str(jar), str(runtime_dir("desktop"))])
    proc = subprocess.run([find_java(java), "-cp", cp, "rb.desktop.DesktopRun", str(out)],
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(f"desktop run failed:\n{proc.stdout}\n{proc.stderr}")
    return Report.load(out, folder)


def _png(width: int, height: int) -> bytes:
    """A plain white PNG (MicroEmulator sizes its window from the device's background image)."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + b"\xff" * width for _ in range(height))      # greyscale, filter 0
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def device_profile(emulator_jar, folder: Path, width: int, height: int) -> str:
    """Writes a MicroEmulator device of the given screen size into folder; returns its descriptor path.

    MicroEmulator's own --resizableDevice option sizes the window but keeps the area the app draws
    in at 176x176, so the app would not show its real layout. This profile is MicroEmulator's
    resizable device (LGPL-2.1+ or Apache-2.0) with the screen, drawing area and soft keys moved.
    """
    with zipfile.ZipFile(emulator_jar) as z:
        xml = z.read("org/microemu/device/resizable/device.xml").decode("utf-8")
    edits = [  # (original, replacement); the original device is 176x220 with 22 px bars
        ("<width>176</width>\n            <height>220</height>",
         f"<width>{width}</width>\n            <height>{height}</height>"),
        ("<y>22</y>\n            <width>176</width>\n            <height>176</height>",
         f"<y>22</y>\n            <width>{width}</width>\n            <height>{height - 44}</height>"),
        ("<x>78</x>\n                <y>206</y>", f"<x>{width // 2 - 10}</x>\n                <y>{height - 14}</y>"),
        ("<x>88</x>\n                <y>206</y>", f"<x>{width // 2}</x>\n                <y>{height - 14}</y>"),
        ("<x>1</x>\n                <y>203</y>", f"<x>1</x>\n                <y>{height - 17}</y>"),
        ("<x>106</x>\n                <y>203</y>", f"<x>{width - 70}</x>\n                <y>{height - 17}</y>"),
        ('<display resizable="true">', '<display resizable="false">'),
    ]
    for old, new in edits:
        if xml.count(old) != 1:
            raise RuntimeError("unexpected MicroEmulator device file; cannot set the screen size")
        xml = xml.replace(old, new)
    d = folder / "rbdevice"
    d.mkdir(parents=True, exist_ok=True)
    (d / "device.xml").write_text(xml, encoding="utf-8")
    (d / "normal.png").write_bytes(_png(width, height))
    return "rbdevice/device.xml"


def emulate(export, java: str | None = None, width: int = 240, height: int = 320) -> int:
    """Opens the benchmark in MicroEmulator (downloaded on first use). Blocks until it is closed.
    Results are saved under ~/.microemulator/filesystem/ (the emulator's memory card)."""
    if width < 96 or height < 96:
        raise ValueError("screen size must be at least 96x96")
    _, jar = _export_dir(export)
    emu = _tools.fetch("microemulator")
    with tempfile.TemporaryDirectory() as tmp:
        device = device_profile(emu, Path(tmp), width, height)
        cp = os.pathsep.join([str(emu), str(_tools.fetch("microemu-jsr-75")), tmp, str(jar)])
        cmd = [find_java(java), "-cp", cp, "org.microemu.app.Main", "--device", device,
               "--impl", "org.microemu.cldc.file.FileSystem", MIDLET_CLASS]
        return subprocess.call(cmd)
