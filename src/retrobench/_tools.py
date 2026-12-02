"""Downloads (and caches) the third-party jars retrobench needs, checked against pinned SHA-256s.

None of these are bundled with retrobench: they are fetched from Maven Central on first use.

* MicroEmulator (LGPL-2.1+ or Apache-2.0) and its JSR-75 extension: the optional emulator.
* CLDC / MIDP / JSR-75 / JSR-135 (camera) API jars (from MicroEmulator) and ProGuard (GPL-2.0, run as a separate
  program) are only used by ``scripts/build_runtime.py`` when developing retrobench itself.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path

MAVEN = "https://repo1.maven.org/maven2"

# name -> (path on Maven Central, sha256)
JARS = {
    "microemulator": ("org/microemu/microemulator/2.0.4/microemulator-2.0.4.jar",
                      "dbd5f3eb8365d3e839d6a203149e0e3776fc1a0585e16ac1fc23f76c9fcae1c6"),
    "microemu-jsr-75": ("org/microemu/microemu-jsr-75/2.0.4/microemu-jsr-75-2.0.4.jar",
                        "d4372cf344ee03f0261ae58bd3d2becb4aed98272bca7c6bb98749efd11b4601"),
    "microemu-jsr-135": ("org/microemu/microemu-jsr-135/2.0.4/microemu-jsr-135-2.0.4.jar",
                         "9de8726d16d559da98bd36b30e83c992ced946200e80d93a9f4c61f71ceda6af"),
    "cldcapi11": ("org/microemu/cldcapi11/2.0.4/cldcapi11-2.0.4.jar",
                  "f86f41bfb4097e4bd9cdfeca528960f6977cbda0f5785342adef9909a6a3baef"),
    "midpapi20": ("org/microemu/midpapi20/2.0.4/midpapi20-2.0.4.jar",
                  "b7f6ed5e0344c7000643ecc114e6edff3587e8e77face546af0e12ffd6dbe826"),
    "proguard-base": ("com/guardsquare/proguard-base/7.10.0/proguard-base-7.10.0.jar",
                      "022854eb4c6f4bd761b2e3ff19d832e98227ff498fd8fcc788b313f55810a555"),
    "proguard-core": ("com/guardsquare/proguard-core/9.4.0/proguard-core-9.4.0.jar",
                      "7af7c47c173711aca9edee7482ec27b33eb0a20345279d88022cb34f71710407"),
    "kotlin-stdlib": ("org/jetbrains/kotlin/kotlin-stdlib/2.4.0/kotlin-stdlib-2.4.0.jar",
                      "ccb14ff83fabcb11458b798dbc9824748ccdffeec79c9aba789e6ed1cda86b1c"),
    "gson": ("com/google/code/gson/gson/2.11.0/gson-2.11.0.jar",
             "57928d6e5a6edeb2abd3770a8f95ba44dce45f3b23b7a9dc2b309c581552a78b"),
    "log4j-api": ("org/apache/logging/log4j/log4j-api/2.26.1/log4j-api-2.26.1.jar",
                  "f1810a4704ccce019d02bba029dc02a4f2ac0c997f647b465e7d409c1927f822"),
    "log4j-core": ("org/apache/logging/log4j/log4j-core/2.26.1/log4j-core-2.26.1.jar",
                   "2ec8c3bf5a6d7c89be8620116a2fc973f7dda1ad0261ad393c4d4726edfd3dcb"),
    "json": ("org/json/json/20231013/json-20231013.jar",
             "0f18192df289114e17aa1a0d0a7f8372cc9f5c7e4f7e39adcf8906fe714fa7d3"),
}

PROGUARD = ["proguard-base", "proguard-core", "kotlin-stdlib", "gson", "log4j-api", "log4j-core", "json"]


def cache_dir() -> Path:
    """$RETROBENCH_CACHE, else ~/.cache/retrobench (or $XDG_CACHE_HOME/retrobench)."""
    env = os.environ.get("RETROBENCH_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "retrobench"


def fetch(name: str) -> Path:
    """Returns the local path of a pinned jar, downloading it once."""
    rel, sha = JARS[name]
    dest = cache_dir() / "jars" / os.path.basename(rel)
    if dest.exists() and _sha256(dest) == sha:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{MAVEN}/{rel}"
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f, urllib.request.urlopen(url, timeout=60) as r:
            shutil.copyfileobj(r, f)
        got = _sha256(Path(tmp))
        if got != sha:
            raise RuntimeError(f"checksum mismatch for {url}: expected {sha}, got {got}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()
