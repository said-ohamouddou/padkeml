"""Command line: retrobench report | verify | emulate | info."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ._version import __version__


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="retrobench",
                                 description="Benchmark PyTorch CNNs on old Java ME phones.")
    ap.add_argument("--version", action="version", version=f"retrobench {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("report", help="summarise a results file saved by the phone")
    r.add_argument("results", help="results file (rb_<name>_<n>.json, or .txt from older jars) copied from the phone")
    r.add_argument("--ref", help="export folder (adds parity check and MACs per layer)")
    r.add_argument("--json", help="also write the full report as JSON here")
    r.add_argument("--layers-csv", help="also write the per-layer timings as CSV here")

    v = sub.add_parser("verify", help="run the exported model on this computer and check it against PyTorch")
    v.add_argument("export_dir")
    v.add_argument("--java", help="java executable")

    e = sub.add_parser("emulate", help="open the benchmark in MicroEmulator (downloads it once)")
    e.add_argument("export_dir")
    e.add_argument("--java", help="java executable")
    e.add_argument("--size", default="240x320", help="screen size, e.g. 240x320")

    i = sub.add_parser("info", help="show what an export contains")
    i.add_argument("export_dir")

    a = ap.parse_args(argv)
    if a.cmd == "report":
        from .report import Report
        rep = Report.load(a.results, a.ref)
        print(rep)
        if a.json:
            rep.to_json(a.json)
        if a.layers_csv:
            rep.layers_csv(a.layers_csv)
        p = rep.parity()
        return 1 if p is not None and not p.get("ok") else 0
    if a.cmd == "verify":
        from .runner import verify
        rep = verify(a.export_dir, a.java)
        print(rep)
        p = rep.parity()
        return 0 if p and p.get("ok") else 1
    if a.cmd == "emulate":
        from .runner import emulate
        w, h = (int(s) for s in a.size.lower().split("x"))
        print("Results are saved in ~/.microemulator/filesystem/ (the emulator's memory card).")
        return emulate(a.export_dir, a.java, w, h)
    if a.cmd == "info":
        info = json.loads((Path(a.export_dir) / "export.json").read_text())
        from .export import ExportResult
        d = Path(a.export_dir)
        print(ExportResult(d, d / info["jar"], d / info["jad"], d / "reference.npz", d / "export.json", info))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
