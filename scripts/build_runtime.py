"""Developer script: compile the Java runtime and store it inside the Python package.

Users never run this: the compiled classes in src/retrobench/_runtime/ ship with the wheel.
Run it after changing anything in java/:

    python scripts/build_runtime.py [--jdk8 /usr/lib/jvm/java-8-openjdk-amd64]

Needs a JDK 8 (the last javac that can emit Java 1.3 bytecode, which CLDC phones need).
ProGuard adds the CLDC "preverify" StackMap data phones require.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from retrobench import _tools  # noqa: E402

PHONE_SRC = ROOT / "java" / "phone"
DESKTOP_SRC = ROOT / "java" / "desktop"
OUT = ROOT / "src" / "retrobench" / "_runtime"


def find_jdk8(given: str | None) -> Path:
    candidates = [given, os.environ.get("RETROBENCH_JDK8")]
    candidates += sorted(glob.glob("/usr/lib/jvm/*8*")) + sorted(glob.glob("/Library/Java/JavaVirtualMachines/*1.8*/Contents/Home"))
    for c in candidates:
        if c and (Path(c) / "bin" / "javac").exists():
            out = subprocess.run([str(Path(c) / "bin" / "javac"), "-version"], capture_output=True, text=True)
            if "1.8" in (out.stdout + out.stderr):
                return Path(c)
    sys.exit("JDK 8 not found: pass --jdk8 or set RETROBENCH_JDK8")


def run(cmd):
    print("+", " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--jdk8")
    args = ap.parse_args()
    jdk = find_jdk8(args.jdk8)
    api = [_tools.fetch(n) for n in ("cldcapi11", "midpapi20", "microemu-jsr-75", "microemu-jsr-135")]
    proguard_cp = os.pathsep.join(str(_tools.fetch(n)) for n in _tools.PROGUARD)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        classes = tmp / "classes"
        classes.mkdir()
        sources = sorted(PHONE_SRC.rglob("*.java"))
        run([jdk / "bin" / "javac", "-source", "1.3", "-target", "1.3", "-g:none", "-nowarn", "-Xlint:-options",
             "-encoding", "UTF-8", "-bootclasspath", os.pathsep.join(map(str, api)), "-d", classes, *sources])

        raw = tmp / "raw.jar"
        with zipfile.ZipFile(raw, "w") as z:
            for f in sorted(classes.rglob("*.class")):
                z.write(f, f.relative_to(classes).as_posix())
        verified = tmp / "verified.jar"
        run(["java", "-cp", proguard_cp, "proguard.ProGuard",
             "-injars", raw, "-outjars", verified,
             *sum((["-libraryjars", a] for a in api), []),
             "-microedition", "-dontshrink", "-dontoptimize", "-dontobfuscate", "-dontnote",
             "-dontwarn", "org.microemu.**"])

        phone_out = OUT / "phone"
        if phone_out.exists():
            shutil.rmtree(phone_out)
        with zipfile.ZipFile(verified) as z:
            for name in z.namelist():
                if name.endswith(".class"):
                    target = phone_out / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(z.read(name))

        desktop_out = OUT / "desktop"
        if desktop_out.exists():
            shutil.rmtree(desktop_out)
        desktop_out.mkdir(parents=True)
        run([jdk / "bin" / "javac", "-source", "8", "-target", "8", "-nowarn", "-encoding", "UTF-8",
             "-cp", phone_out, "-d", desktop_out, *sorted(DESKTOP_SRC.rglob("*.java"))])

    n = len(list((OUT / "phone").rglob("*.class")))
    print(f"runtime built: {n} phone classes in {OUT / 'phone'}, desktop runner in {OUT / 'desktop'}")


if __name__ == "__main__":
    main()
