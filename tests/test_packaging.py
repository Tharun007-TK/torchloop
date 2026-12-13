"""Packaging tests: lazy imports keep `import torchloop` light."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

import torchloop

SRC = Path(__file__).resolve().parents[1] / "src"


def _run(code: str) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return result.stdout.strip()


def test_import_torchloop_loads_no_heavy_modules() -> None:
    out = _run(
        "import sys, torchloop; "
        "heavy = ('tensorflow', 'onnx', 'onnx2tf', 'matplotlib', 'sklearn', "
        "'torch', 'wandb', 'mlflow'); "
        "print(','.join(m for m in heavy if m in sys.modules))"
    )
    assert out == ""


def test_import_trainer_does_not_load_export_stack() -> None:
    out = _run(
        "import sys; from torchloop import Trainer; "
        "heavy = ('tensorflow', 'onnx', 'onnx2tf', 'matplotlib'); "
        "print(','.join(m for m in heavy if m in sys.modules))"
    )
    assert out == ""


@pytest.mark.parametrize("name", [n for n in torchloop.__all__ if n != "__version__"])
def test_every_public_name_resolves(name: str) -> None:
    assert getattr(torchloop, name) is not None


def test_unknown_attribute_raises() -> None:
    with pytest.raises(AttributeError, match="no attribute 'nope'"):
        torchloop.nope  # noqa: B018


def test_dir_lists_public_names() -> None:
    assert set(torchloop.__all__) <= set(dir(torchloop))
