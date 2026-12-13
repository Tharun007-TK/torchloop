"""Command line interface: ``torchloop doctor``.

Run ``torchloop doctor`` (or ``python -m torchloop.cli doctor``) and paste the
output into bug reports.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import platform
import sys
from typing import Any, Optional

_PACKAGES = (
    ("torch", "torch"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
    ("onnxscript", "onnxscript"),
    ("onnx2tf", "onnx2tf"),
    ("litert", "ai-edge-litert"),
    ("tensorflow", "tensorflow"),
    ("coremltools", "coremltools"),
    ("numpy", "numpy"),
)


def _version(dist: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def doctor() -> dict[str, Any]:
    """Versions and capabilities of this torchloop installation.

    Returns a dict with Python, torchloop and dependency versions (None when
    not installed), the torch build (CUDA version or "cpu"), the TFLite
    backend ``backend="auto"`` will pick, whether CoreML export works here and
    a note when onnx2tf pins numpy.
    """
    from torchloop import __version__

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torchloop": __version__,
    }
    for key, dist in _PACKAGES:
        info[key] = _version(dist)
    if info["tensorflow"] is None:
        info["tensorflow"] = _version("tensorflow-cpu")

    info["torch_build"] = None
    if info["torch"] is not None:
        try:
            import torch

            info["torch_build"] = (
                f"cuda {torch.version.cuda}" if torch.version.cuda else "cpu"
            )
            info["cuda_available"] = bool(torch.cuda.is_available())
        except Exception as exc:  # broken install: report, don't crash
            info["torch_build"] = f"import failed: {exc}"

    try:
        from torchloop.edge.tflite import select_backend

        info["tflite_backend_auto"] = select_backend("auto", "full_integer")
    except Exception as exc:
        info["tflite_backend_auto"] = f"unavailable: {exc}"

    info["coreml_supported"] = (
        sys.platform == "darwin" and info["coremltools"] is not None
    )
    info["numpy_note"] = _numpy_pin_note()
    return info


def _numpy_pin_note() -> Optional[str]:
    try:
        requires = importlib.metadata.requires("onnx2tf") or []
    except importlib.metadata.PackageNotFoundError:
        return None
    for req in requires:
        name = req.split(";")[0].strip()
        if name.replace(" ", "").startswith("numpy=="):
            return f"onnx2tf pins {name}; pip may have changed your numpy version"
    return None


def _print_doctor(info: dict[str, Any]) -> None:
    width = max(len(k) for k in info)
    for key, value in info.items():
        shown = "not installed" if value is None and key in dict(_PACKAGES) else value
        if shown is None:
            continue
        print(f"{key:<{width}}  {shown}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="torchloop",
        description="torchloop command line tools",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("doctor", help="print versions and backends (for bug reports)")
    args = parser.parse_args(argv)
    if args.command == "doctor":
        _print_doctor(doctor())
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
