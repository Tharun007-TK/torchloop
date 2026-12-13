"""Tests for the exporter module (conversion backends are mocked here;
real conversions live in tests/test_tflite.py)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from torchloop import Exporter
from torchloop import exporter as exporter_mod


class SimpleCNN(nn.Module):
    """Small model used for export tests."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


@pytest.fixture
def model() -> nn.Module:
    return SimpleCNN()


@pytest.fixture
def input_shape() -> tuple[int, int, int, int]:
    return (1, 3, 16, 16)


@pytest.fixture
def onnx_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    stub = types.SimpleNamespace(
        load=lambda p: object(),
        checker=types.SimpleNamespace(check_model=lambda m: None),
    )
    monkeypatch.setitem(sys.modules, "onnx", stub)


@pytest.fixture
def convert_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_convert(onnx_path, output_path, **kwargs):
        calls.append({"onnx_path": Path(onnx_path), **kwargs})
        Path(output_path).write_bytes(b"tflite-bytes")
        return {"quantization": kwargs["quantization"]}

    monkeypatch.setattr(exporter_mod, "convert_onnx_to_tflite", fake_convert)
    monkeypatch.setattr(
        Exporter,
        "to_onnx",
        lambda self, p, opset=18, dynamic_batch=True: Path(p).write_bytes(b"onnx")
        or Path(p),
    )
    return calls


def test_exporter_init_sets_fields(
    model: nn.Module, input_shape: tuple[int, ...]
) -> None:
    exporter = Exporter(model, input_shape=input_shape, device="cpu")
    assert exporter.model is model
    assert exporter.input_shape == input_shape
    assert tuple(exporter._dummy.shape) == input_shape


def test_exporter_init_does_not_move_or_switch_model(model: nn.Module) -> None:
    model.train()
    Exporter(model, input_shape=(1, 3, 16, 16))
    assert model.training is True


def test_to_onnx_raises_without_onnx(
    monkeypatch: pytest.MonkeyPatch, model: nn.Module, input_shape: tuple[int, ...]
) -> None:
    monkeypatch.setitem(sys.modules, "onnx", None)
    exporter = Exporter(model, input_shape=input_shape, device="cpu")

    with pytest.raises(ImportError, match="onnx is required"):
        exporter.to_onnx("x.onnx")


def test_to_onnx_writes_file_with_mocked_backend(
    monkeypatch: pytest.MonkeyPatch,
    onnx_stub: None,
    model: nn.Module,
    input_shape: tuple[int, ...],
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}

    def fake_export(_model, _dummy, path, **kwargs):
        captured.update(kwargs)
        Path(path).write_bytes(b"onnx")

    monkeypatch.setattr(torch.onnx, "export", fake_export)
    exporter = Exporter(model, input_shape=input_shape, device="cpu")
    out = exporter.to_onnx(tmp_path / "model.onnx")

    assert out.exists()
    assert out.suffix == ".onnx"
    assert captured["opset_version"] == 18


def test_to_tflite_float32_by_default(
    convert_calls: list, model: nn.Module, input_shape: tuple[int, ...], tmp_path: Path
) -> None:
    out = Exporter(model, input_shape).to_tflite(tmp_path / "model.tflite")
    assert out.read_bytes() == b"tflite-bytes"
    assert convert_calls[0]["quantization"] == "float32"


def test_to_tflite_quantize_without_calibration_is_dynamic_range(
    convert_calls: list, model: nn.Module, input_shape: tuple[int, ...], tmp_path: Path
) -> None:
    with pytest.warns(UserWarning, match="NOT full int8"):
        Exporter(model, input_shape).to_tflite(tmp_path / "m.tflite", quantize=True)
    assert convert_calls[0]["quantization"] == "dynamic_range"


def test_to_tflite_full_int8_with_calibration(
    convert_calls: list, model: nn.Module, input_shape: tuple[int, ...], tmp_path: Path
) -> None:
    exp = Exporter(model, input_shape)
    exp.to_tflite(
        tmp_path / "m.tflite",
        quantize=True,
        calibration_data=torch.randn(5, 3, 16, 16),
    )
    call = convert_calls[0]
    assert call["quantization"] == "full_integer"
    assert call["calibration"].shape == (5, 3, 16, 16)
    assert exp.last_result["quantization"] == "full_integer"


def test_to_tflite_float16(
    convert_calls: list, model: nn.Module, input_shape: tuple[int, ...], tmp_path: Path
) -> None:
    Exporter(model, input_shape).to_tflite(
        tmp_path / "m.tflite", quantize=True, quantize_type="float16"
    )
    assert convert_calls[0]["quantization"] == "float16"


def test_to_tflite_uses_explicit_onnx_path(
    convert_calls: list, model: nn.Module, input_shape: tuple[int, ...], tmp_path: Path
) -> None:
    explicit = tmp_path / "explicit.onnx"
    out = Exporter(model, input_shape).to_tflite(
        tmp_path / "m.tflite", onnx_path=explicit
    )
    assert convert_calls[0]["onnx_path"] == explicit
    assert out.exists()


def test_to_tflite_leaves_no_temp_folder(
    convert_calls: list, model: nn.Module, input_shape: tuple[int, ...], tmp_path: Path
) -> None:
    Exporter(model, input_shape).to_tflite(tmp_path / "m.tflite")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.onnx", "m.tflite"]


def test_to_onnx_propagates_export_errors(
    monkeypatch: pytest.MonkeyPatch,
    onnx_stub: None,
    model: nn.Module,
    input_shape: tuple[int, ...],
    tmp_path: Path,
) -> None:
    def boom(*_args, **_kwargs):
        raise OSError("bad path")

    monkeypatch.setattr(torch.onnx, "export", boom)
    exporter = Exporter(model, input_shape=input_shape, device="cpu")
    with pytest.raises(OSError, match="bad path"):
        exporter.to_onnx(tmp_path / "broken.onnx")
