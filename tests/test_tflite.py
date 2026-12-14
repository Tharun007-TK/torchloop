"""Tests for torchloop.edge.tflite: unit tests plus real (slow) conversions."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import sys
import types
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchloop.edge import deploy_to_edge
from torchloop.edge import tflite as tfl

# ---------------------------------------------------------------------------
# calibration_array
# ---------------------------------------------------------------------------


def test_calibration_array_from_tensor() -> None:
    arr = tfl.calibration_array(torch.randn(10, 3, 8, 8), (1, 3, 8, 8))
    assert arr.shape == (10, 3, 8, 8)
    assert arr.dtype == np.float32


def test_calibration_array_from_ndarray_float64() -> None:
    arr = tfl.calibration_array(np.zeros((4, 16)), (1, 16))
    assert arr.dtype == np.float32 and arr.shape == (4, 16)


def test_calibration_array_from_dataloader_uses_inputs_only() -> None:
    ds = TensorDataset(torch.randn(20, 16), torch.randint(0, 3, (20,)))
    arr = tfl.calibration_array(DataLoader(ds, batch_size=8), (1, 16))
    assert arr.shape == (20, 16)


def test_calibration_array_from_iterable_of_batches() -> None:
    batches = [np.ones((3, 16)), np.ones((2, 16))]
    assert tfl.calibration_array(batches, (1, 16)).shape == (5, 16)


def test_calibration_array_single_sample() -> None:
    assert tfl.calibration_array(torch.randn(3, 8, 8), (1, 3, 8, 8)).shape == (
        1, 3, 8, 8,
    )


def test_calibration_array_caps_samples() -> None:
    loader = DataLoader(TensorDataset(torch.randn(500, 4)), batch_size=64)
    assert tfl.calibration_array(loader, (1, 4)).shape == (200, 4)
    assert tfl.calibration_array(loader, (1, 4), max_samples=10).shape == (10, 4)


def test_calibration_array_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError, match="sample shape"):
        tfl.calibration_array(torch.randn(4, 8), (1, 16))


def test_calibration_array_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        tfl.calibration_array([], (1, 16))


def test_calibration_array_rejects_bad_type() -> None:
    with pytest.raises(TypeError):
        tfl.calibration_array(42, (1, 16))


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("onnx_shape", "tflite_shape", "layout"),
    [
        ((1, 16), (1, 16), "NC"),
        ((1, 3, 32, 32), (1, 32, 32, 3), "NHWC"),
        ((1, 3, 32, 32), (1, 3, 32, 32), "NCHW"),
        ((1, 4, 50), (1, 50, 4), "NWC"),
        ((1, 3, 3, 3), (1, 3, 3, 3), "NHWC"),  # ambiguous: onnx2tf default
    ],
)
def test_layout_detection(onnx_shape, tflite_shape, layout) -> None:
    assert tfl._layout_for(onnx_shape, tflite_shape) == layout


def test_to_layout_moves_channels_last() -> None:
    x = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
    y = tfl.to_layout(x, "NHWC")
    assert y.shape == (2, 4, 5, 3)
    assert y[1, 2, 3, 1] == x[1, 1, 2, 3]
    assert tfl.to_layout(x, "NCHW") is x
    assert tfl.to_layout(np.zeros((2, 16)), "NC").shape == (2, 16)


# ---------------------------------------------------------------------------
# version detection and backend selection
# ---------------------------------------------------------------------------


def test_onnx2tf_major_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(importlib.metadata, "version", lambda _n: "2.6.9")
    assert tfl.onnx2tf_major_version() == 2
    monkeypatch.setattr(importlib.metadata, "version", lambda _n: "1.28.8")
    assert tfl.onnx2tf_major_version() == 1


def test_onnx2tf_major_version_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("onnx2tf")

    monkeypatch.setattr(importlib.metadata, "version", missing)
    assert tfl.onnx2tf_major_version() is None


def _env(monkeypatch: pytest.MonkeyPatch, major: int | None, has_tf: bool) -> None:
    monkeypatch.setattr(tfl, "onnx2tf_major_version", lambda: major)
    monkeypatch.setattr(tfl, "tensorflow_available", lambda: has_tf)


@pytest.mark.parametrize(
    ("major", "has_tf", "quant", "expected"),
    [
        (2, False, "full_integer", "direct"),
        (2, True, "full_integer", "direct"),
        (2, True, "float16", "tensorflow"),
        (2, False, "float16", "direct"),
        (1, True, "full_integer", "tensorflow"),
    ],
)
def test_select_backend_auto(monkeypatch, major, has_tf, quant, expected) -> None:
    _env(monkeypatch, major, has_tf)
    assert tfl.select_backend("auto", quant) == expected


def test_select_backend_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, 2, False)
    assert tfl.select_backend("direct") == "direct"
    with pytest.raises(RuntimeError, match=r"torchloop\[tensorflow\]"):
        tfl.select_backend("tensorflow")
    _env(monkeypatch, 1, True)
    with pytest.raises(RuntimeError, match="onnx2tf>=2"):
        tfl.select_backend("direct")
    with pytest.raises(ValueError):
        tfl.select_backend("tflite")


def test_select_backend_without_onnx2tf(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, None, False)
    with pytest.raises(RuntimeError, match="onnx2tf is not installed"):
        tfl.select_backend()


# ---------------------------------------------------------------------------
# fallback and side effects (onnx2tf mocked)
# ---------------------------------------------------------------------------


def _fake_describe(_path: Any) -> dict[str, Any]:
    return {"input_dtype": "int8", "output_dtype": "int8"}


def test_direct_failure_falls_back_to_tensorflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _env(monkeypatch, 2, True)
    used: list[str] = []

    def fake_convert_with(backend, onnx_path, output_path, *_args):
        used.append(backend)
        if backend == "direct":
            raise RuntimeError("unsupported op")
        Path(output_path).write_bytes(b"x")
        return "NC"

    monkeypatch.setattr(tfl, "_convert_with", fake_convert_with)
    monkeypatch.setattr(tfl, "describe_tflite", _fake_describe)
    with pytest.warns(UserWarning, match="retrying with the TensorFlow backend"):
        result = tfl.convert_onnx_to_tflite(
            tmp_path / "m.onnx", tmp_path / "m.tflite",
            quantization="full_integer", calibration=np.zeros((2, 4), np.float32),
        )
    assert used == ["direct", "tensorflow"]
    assert result["tflite_backend"] == "tensorflow"
    assert result["quantization"] == "full_integer"


def test_direct_failure_without_tensorflow_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _env(monkeypatch, 2, False)

    def fail(*_args):
        raise RuntimeError("unsupported op")

    monkeypatch.setattr(tfl, "_convert_with", fail)
    with pytest.raises(RuntimeError, match=r"pip install 'torchloop\[tensorflow\]'"):
        tfl.convert_onnx_to_tflite(tmp_path / "m.onnx", tmp_path / "m.tflite")


def test_high_error_reconverts_with_tensorflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _env(monkeypatch, 2, True)
    used: list[str] = []

    def fake_convert_with(backend, *_args):
        used.append(backend)
        return "NC"

    errors = iter([0.2, 0.004])
    monkeypatch.setattr(tfl, "_convert_with", fake_convert_with)
    monkeypatch.setattr(tfl, "describe_tflite", _fake_describe)
    monkeypatch.setattr(
        tfl,
        "verify_tflite",
        lambda *_a: {"max_abs_error": 0.1, "relative_error": next(errors)},
    )
    with pytest.warns(UserWarning, match="re-converting"):
        result = tfl.convert_onnx_to_tflite(
            tmp_path / "m.onnx", tmp_path / "m.tflite",
            quantization="full_integer", calibration=np.zeros((2, 4), np.float32),
            reference_fn=lambda x: x,
        )
    assert used == ["direct", "tensorflow"]
    assert result["relative_error"] == 0.004
    assert result["tflite_backend"] == "tensorflow"


def test_high_error_without_tensorflow_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _env(monkeypatch, 2, False)
    monkeypatch.setattr(tfl, "_convert_with", lambda *_a: "NC")
    monkeypatch.setattr(tfl, "describe_tflite", _fake_describe)
    monkeypatch.setattr(
        tfl, "verify_tflite", lambda *_a: {"max_abs_error": 1.0, "relative_error": 0.16}
    )
    with pytest.warns(UserWarning, match="differs from PyTorch by 16.0%"):
        tfl.convert_onnx_to_tflite(
            tmp_path / "m.onnx", tmp_path / "m.tflite",
            quantization="full_integer", calibration=np.zeros((2, 4), np.float32),
            reference_fn=lambda x: x,
        )


def test_full_integer_requires_calibration(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="calibration"):
        tfl.convert_onnx_to_tflite(
            tmp_path / "m.onnx", tmp_path / "m.tflite", quantization="full_integer"
        )


def test_run_onnx2tf_restores_warning_filters_and_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """onnx2tf runs simplefilter('ignore') on import; that must not leak."""
    seen: dict[str, Any] = {}

    def convert(**kwargs: Any) -> None:
        warnings.simplefilter("ignore", Warning)
        seen["cwd"] = os.getcwd()
        seen["kwargs"] = kwargs
        Path("junk.npy").write_bytes(b"x")  # written into cwd

    monkeypatch.setitem(sys.modules, "onnx2tf", types.SimpleNamespace(convert=convert))
    filters_before = list(warnings.filters)
    cwd_before = os.getcwd()
    work = tmp_path / "work"
    work.mkdir()

    tfl._run_onnx2tf(work, input_onnx_file_path="m.onnx")

    assert warnings.filters == filters_before
    assert os.getcwd() == cwd_before
    assert Path(seen["cwd"]).resolve() == work.resolve()
    assert (work / tfl._ONNX2TF_SAMPLE_FILE).exists()  # offline RGB sample
    assert not (Path(cwd_before) / "junk.npy").exists()
    with pytest.warns(UserWarning):
        warnings.warn("still visible", UserWarning)


def test_verify_tflite_with_fake_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeInterp:
        def get_input_details(self):
            return [{"index": 0, "shape": [1, 4], "dtype": np.int8,
                     "quantization": (0.1, 0)}]

        def get_output_details(self):
            return [{"index": 1, "shape": [1, 2], "dtype": np.int8,
                     "quantization": (0.5, 0)}]

        def set_tensor(self, _i, x):
            self.x = x

        def invoke(self):
            pass

        def get_tensor(self, _i):
            return np.array([[2, -2]], dtype=np.int8)  # -> [1.0, -1.0]

    monkeypatch.setattr(tfl, "load_interpreter", lambda *_a, **_k: FakeInterp())
    samples = np.zeros((3, 4), np.float32)
    def reference(b):
        return np.tile([1.0, -0.5], (len(b), 1))

    res = tfl.verify_tflite("m.tflite", samples, reference, "NC")
    assert res["max_abs_error"] == pytest.approx(0.5)
    # outputs span -0.5 .. 1.0, so 0.5 is a third of the range
    assert res["relative_error"] == pytest.approx(0.5 / 1.5)


# ---------------------------------------------------------------------------
# Real conversions (no mocks)
# ---------------------------------------------------------------------------

_HAS_STACK = all(
    importlib.util.find_spec(m) is not None
    for m in ("onnx", "onnx2tf", "onnxscript")
) and (
    importlib.util.find_spec("ai_edge_litert") is not None
    or importlib.util.find_spec("tensorflow") is not None
)
real = pytest.mark.skipif(not _HAS_STACK, reason="export stack not installed")


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TinyCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        return self.fc(torch.flatten(self.pool(x), 1))


def _assert_full_int8(result: dict[str, Any], folder: Path, name: str) -> None:
    assert result["quantization"] == "full_integer"
    assert result["quantized"] is True
    assert result["input_dtype"] == "int8"
    assert result["output_dtype"] == "int8"
    assert result["input_scale"] > 0 and result["output_scale"] > 0
    assert result["relative_error"] < 0.05, result
    counts = tfl.tensor_dtypes(result["artifact_path"])
    assert counts.get("float32", 0) == 0, counts
    # only the artifacts: no onnx2tf leftovers, no SavedModel folder
    assert sorted(p.name for p in folder.iterdir()) == [
        f"{name}.h", f"{name}.json", f"{name}.onnx", f"{name}.tflite",
    ]
    assert result["tensor_arena_bytes"] > 0


@real
@pytest.mark.slow
def test_real_esp32_mlp_full_int8(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = MLP().train()
    calib = torch.randn(64, 16)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # converter chatter
        result = deploy_to_edge(
            model, "esp32", (1, 16), str(tmp_path / "mlp.tflite"),
            calibration_data=calib,
        )
    _assert_full_int8(result, tmp_path, "mlp")
    assert result["input_layout"] == "NC"
    assert model.training is True


@real
@pytest.mark.slow
def test_real_esp32_cnn_full_int8(tmp_path: Path) -> None:
    torch.manual_seed(0)
    model = TinyCNN()
    calib = torch.rand(64, 1, 28, 28)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = deploy_to_edge(
            model, "esp32", (1, 1, 28, 28), str(tmp_path / "cnn.tflite"),
            calibration_data=DataLoader(
                TensorDataset(calib, torch.zeros(64)), batch_size=16
            ),
        )
    _assert_full_int8(result, tmp_path, "cnn")
    assert result["input_layout"] == "NHWC"
    assert result["input_shape"] == [1, 28, 28, 1]


@real
@pytest.mark.slow
def test_real_export_keeps_warning_filters(tmp_path: Path) -> None:
    before = list(warnings.filters)
    result = deploy_to_edge(
        MLP(), "android", (1, 16), str(tmp_path / "m.tflite"), quantize=False
    )
    assert warnings.filters == before
    assert result["quantization"] == "float32"
    assert result["input_dtype"] == "float32"
    assert result["relative_error"] < 1e-3


@real
@pytest.mark.slow
def test_real_relative_output_path(tmp_path: Path, monkeypatch) -> None:
    """onnx2tf runs in a temp cwd; relative paths must still work."""
    monkeypatch.chdir(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = deploy_to_edge(
            MLP(), "esp32", (1, 16), "out/rel.tflite",
            calibration_data=torch.randn(32, 16),
        )
    assert (tmp_path / "out" / "rel.tflite").exists()
    assert result["quantization"] == "full_integer"


def test_find_tflite_picks_exact_suffix(tmp_path: Path) -> None:
    """*_integer_quant must not pick *_full_integer_quant (int8_io=False bug)."""
    for name in ("m_full_integer_quant.tflite", "m_integer_quant.tflite",
                 "m_integer_quant_with_int16_act.tflite"):
        (tmp_path / name).write_bytes(b"x")
    found = tfl._find_tflite(tmp_path, "_integer_quant.tflite")
    assert found.name == "m_integer_quant.tflite"
    assert tfl._find_tflite(tmp_path, "_full_integer_quant.tflite").name == (
        "m_full_integer_quant.tflite"
    )


def test_onnx2tf_output_is_captured_and_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd
) -> None:
    """N9: progress output is swallowed; on failure its tail is in the error."""

    def convert(**_kwargs: Any) -> None:
        print("progress " * 50)
        print("Unsupported op: DFT", file=sys.stderr)
        raise ValueError("lowering failed")

    monkeypatch.setitem(sys.modules, "onnx2tf", types.SimpleNamespace(convert=convert))
    work = tmp_path / "w"
    work.mkdir()
    with pytest.raises(tfl.Onnx2TfError, match="lowering failed") as info:
        tfl._run_onnx2tf(work, input_onnx_file_path="m.onnx")
    assert "Unsupported op: DFT" in str(info.value)
    out, err = capfd.readouterr()
    assert "progress" not in out and "Unsupported op" not in err


def test_quiet_native_output_captures_file_descriptors(capfd, caplog) -> None:
    """C++ libraries (TensorFlow) write to fds 1/2 directly; keep them quiet."""
    import logging

    with caplog.at_level(logging.DEBUG, logger="torchloop"):
        with tfl._quiet_native_output():
            os.write(1, b"native stdout line\n")
            os.write(2, b"native stderr line\n")
    out, err = capfd.readouterr()
    assert "native" not in out and "native" not in err
    assert "native stderr line" in caplog.text
    os.write(2, b"after\n")  # descriptors restored
    assert "after" in capfd.readouterr().err


def test_relative_error_uses_output_range() -> None:
    ref = np.array([[-2.0, 1.0, 3.0]])
    assert tfl.relative_error(0.5, ref) == pytest.approx(0.5 / 5.0)


def test_relative_error_is_stable_for_near_zero_outputs() -> None:
    """Small outputs on both sides of zero (a barely trained model): the old
    max|output| measure called a 0.085 error 57%; it is 28% of the range."""
    ref = np.array([-0.15, 0.02, 0.15])
    assert 0.085 / np.max(np.abs(ref)) == pytest.approx(0.567, abs=1e-3)
    assert tfl.relative_error(0.085, ref) == pytest.approx(0.085 / 0.30)


def test_relative_error_constant_output_falls_back() -> None:
    assert tfl.relative_error(0.2, np.full((2, 3), 4.0)) == pytest.approx(0.05)
    assert tfl.relative_error(0.0, np.zeros(3)) == 0.0
    assert tfl.relative_error(0.1, np.array([])) == 0.0
