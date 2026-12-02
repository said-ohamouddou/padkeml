"""retrobench: benchmark PyTorch CNNs on old Java ME (J2ME) phones.

    import retrobench
    result = retrobench.export(model, inputs, labels, out_dir="bench")   # -> bench/<name>.jar
    retrobench.verify(result)                                           # optional, needs Java
    # ...run the jar on the phone, then copy the results file back:
    print(retrobench.report("rb_<name>_<n>.json", ref="bench"))
"""

from ._version import __version__
from .convert import UnsupportedModelError
from .export import ConversionCheckError, ExportResult, ModelTooBigError, export, sample
from .photo import prepare_photo
from .report import Report, ResultsFormatError, report
from .runner import JavaNotFoundError, emulate, verify

__all__ = [
    "__version__", "export", "sample", "prepare_photo", "verify", "emulate", "report", "Report", "ExportResult",
    "UnsupportedModelError", "ConversionCheckError", "ModelTooBigError", "ResultsFormatError", "JavaNotFoundError",
]
