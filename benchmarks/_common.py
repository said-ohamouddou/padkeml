"""What every benchmark script shares: the fixed export settings, overwrite protection, and the record
(train.json) that ties each jar to the code, data and recipe that made it."""

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import torch
import torchvision

import retrobench

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"

# docs/benchmark-plan.md: the same for every jar. Passed explicitly, so a change of retrobench's defaults
# cannot change the jars.
SETTINGS = dict(runs=5, warmup=1, profile_reps=1, weights="float32", input_dtype="uint8")


def guard(out: Path, force: bool):
    """Training replaces the frozen jar and weights: refuse unless asked to."""
    if (out / "weights.pt").exists() and not force:
        sys.exit(f"{out / 'weights.pt'} exists: training again would replace a frozen jar (GPU training is not "
                 "bit-reproducible). Use --export-only to make the jar again from these weights, or --force.")


def provenance() -> dict:
    """The code and versions that made a jar."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    scripts = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((ROOT / "benchmarks").glob("*.py"))}
    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "benchmarks", "src", "java")),
            "scripts_sha256": scripts, "argv": sys.argv, "retrobench": retrobench.__version__,
            "torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version()}


def export_and_record(model, x, y, out: Path, name: str, class_names, record: dict, photo=None):
    """Exports the jar with SETTINGS, checks it on the PC (if Java is installed) and writes train.json.
    photo: dict(mean, std) of the training normalisation, for the phone's "Try it" (image jars only)."""
    res = retrobench.export(model.cpu().eval(), x, y, out_dir=out, name=name, class_names=class_names, photo=photo,
                            **SETTINGS)
    print(res)
    record = dict(record, jar=name, model_id=res.info["model_id"], settings=SETTINGS, photo=photo,
                  provenance=provenance())
    (out / "train.json").write_text(json.dumps(record, indent=2))
    try:
        print(retrobench.verify(res))
    except retrobench.JavaNotFoundError:
        print("(Java not installed: the jar was not checked on the PC)")
    return res


def load_weights(model, out: Path):
    model.load_state_dict(torch.load(out / "weights.pt", weights_only=True))
    return model.eval()
