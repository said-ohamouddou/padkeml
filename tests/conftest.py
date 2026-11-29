import pytest
import torch

import retrobench
from retrobench.runner import JavaNotFoundError, find_java


def _has_java():
    try:
        find_java()
        return True
    except JavaNotFoundError:
        return False


HAS_JAVA = _has_java()
needs_java = pytest.mark.skipif(not HAS_JAVA, reason="Java not installed")


@pytest.fixture
def roundtrip(tmp_path):
    """Export a model, run the jar's Java code on the desktop, and check it matches PyTorch."""

    def run(model, x, labels=None, **kw):
        torch.manual_seed(0)
        kw.setdefault("runs", 1)
        kw.setdefault("warmup", 0)
        kw.setdefault("profile_reps", 1)
        res = retrobench.export(model, x, labels, out_dir=tmp_path / "out", **kw)
        assert res.jar.exists() and res.jad.exists()
        if not HAS_JAVA:
            pytest.skip("Java not installed: export checked, desktop run skipped")
        rep = retrobench.verify(res)
        p = rep.parity()
        assert p["ok"], f"parity failed: {p}"
        assert p["agree_with_export"] == 1.0
        return res, rep

    return run
