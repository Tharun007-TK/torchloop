from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from torchloop.edge import deploy as deploy_mod  # noqa: E402
from torchloop.edge import deploy_to_edge, estimate_model  # noqa: E402


class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 4)

    def forward(self, x):
        x = torch.relu(self.conv(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.fc(x)


def test_estimate_model_returns_all_keys():
    """Return all expected estimate keys for a valid model."""
    model = SimpleNet()
    stats = estimate_model(model, (1, 3, 32, 32), target_device="desktop")
    expected = {
        "params",
        "param_size_mb",
        "estimated_ram_mb",
        "estimated_latency_ms",
        "flops",
    }
    assert expected.issubset(stats.keys())


def test_estimate_model_different_devices_change_latency():
    """Use target device profile to produce different latency outputs."""
    model = SimpleNet()
    esp32 = estimate_model(model, (1, 3, 32, 32), target_device="esp32")
    desktop = estimate_model(model, (1, 3, 32, 32), target_device="desktop")
    assert esp32["estimated_latency_ms"] > desktop["estimated_latency_ms"]


def test_estimate_model_larger_input_increases_flops_and_latency():
    """Increase input shape and verify flops and latency rise."""
    model = SimpleNet()
    small = estimate_model(model, (1, 3, 32, 32), target_device="desktop")
    large = estimate_model(model, (1, 3, 224, 224), target_device="desktop")
    assert large["flops"] > small["flops"]
    assert large["estimated_latency_ms"] > small["estimated_latency_ms"]


def test_estimate_model_rejects_invalid_target():
    """Raise ValueError for unsupported estimate target."""
    with pytest.raises(ValueError, match="target_device"):
        estimate_model(
            SimpleNet(),
            (1, 3, 32, 32),
            target_device=cast(Any, "mobile"),
        )


def test_estimate_model_rejects_invalid_input_shape():
    """Raise ValueError when input shape is too small."""
    with pytest.raises(ValueError, match="input_shape"):
        estimate_model(SimpleNet(), (1,), target_device="desktop")


def _fake_export(_model, _shape, output_path, dynamic_axes=None, opset=18):
    Path(output_path).write_bytes(b"onnx")


def _fake_convert(calls: list):
    def convert(onnx_path, output_path, **kwargs):
        calls.append(kwargs)
        Path(output_path).write_bytes(b"tflite")
        return {
            "quantization": kwargs["quantization"],
            "quantized": kwargs["quantization"] != "float32",
            "tflite_backend": "direct",
            "input_layout": "NHWC",
        }

    return convert


@pytest.fixture
def mocked_pipeline(monkeypatch):
    calls: list = []
    monkeypatch.setattr(deploy_mod, "_export_to_onnx", _fake_export)
    monkeypatch.setattr(deploy_mod, "convert_onnx_to_tflite", _fake_convert(calls))
    monkeypatch.setattr(deploy_mod, "estimate_tensor_arena", lambda _p: 4096)
    monkeypatch.setattr(deploy_mod, "_check_mcu_ops", lambda *_a: None)
    monkeypatch.setattr(deploy_mod, "check_tflm_ops", lambda *_a: [])
    monkeypatch.setattr(
        deploy_mod, "verify_onnx", lambda *_a: {"max_abs_error": 0.0}
    )
    monkeypatch.setattr(
        deploy_mod, "to_c_array", lambda p: Path(p).with_suffix(".h")
    )
    return calls


def test_deploy_to_edge_onnx_branch_with_mocked_export(mocked_pipeline, tmp_path: Path):
    """Run jetson deployment branch and verify ONNX artifact output."""
    out = tmp_path / "jetson.onnx"
    result = deploy_to_edge(SimpleNet(), "jetson", (1, 3, 32, 32), str(out))

    assert out.exists()
    assert result["format"] == "onnx"
    assert result["target"] == "jetson"
    assert result["quantized"] is False
    assert mocked_pipeline == []


def test_deploy_to_edge_rpi_tflite_branch(mocked_pipeline, tmp_path: Path):
    """Run rpi branch that converts ONNX to TFLite."""
    out = tmp_path / "rpi.tflite"
    result = deploy_to_edge(
        SimpleNet(), "rpi", (1, 3, 32, 32), str(out), quantize=False
    )
    assert out.exists()
    assert result["format"] == "tflite"
    assert result["quantized"] is False
    assert mocked_pipeline[0]["quantization"] == "float32"


def test_deploy_to_edge_ios_branch(monkeypatch, tmp_path: Path):
    """Run ios branch: no ONNX export, folder size, real quantization reported."""
    calls: list = []

    def fake_coreml(_model, _shape, output_path, **kwargs):
        calls.append(kwargs)
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "weights.bin").write_bytes(b"x" * 2048)
        return "int8_weights"

    def no_onnx(*_a, **_k):
        raise AssertionError("ios must not export ONNX")

    monkeypatch.setattr(deploy_mod, "_export_to_onnx", no_onnx)
    monkeypatch.setattr(deploy_mod, "_convert_to_coreml", fake_coreml)

    out = tmp_path / "ios.mlpackage"
    result = deploy_to_edge(SimpleNet(), "ios", (1, 3, 32, 32), str(out))
    assert out.exists()
    assert result["format"] == "coreml"
    assert result["quantization"] == "int8_weights"
    assert calls[0] == {"quantize": True, "quantize_type": "int8"}
    # size of the folder contents, not the folder inode
    assert result["size_mb"] == round(2048 / (1024 * 1024), 4)
    assert not (tmp_path / "ios.onnx").exists()


class _FakeML:
    def __init__(self, log):
        self.log = log

    def save(self, path):
        self.log["saved"] = path


def _fake_coremltools(log: dict):
    import types

    def convert(traced, **kwargs):
        log["convert"] = kwargs
        log["traced"] = traced
        return _FakeML(log)

    def linear_quantize_weights(mlmodel, config):
        log["quantized"] = config
        return mlmodel

    coreml_opt = types.SimpleNamespace(
        OptimizationConfig=lambda global_config: ("cfg", global_config),
        OpLinearQuantizerConfig=lambda **kw: kw,
        linear_quantize_weights=linear_quantize_weights,
    )
    return types.SimpleNamespace(
        TensorType=lambda **kw: ("TensorType", kw),
        target=types.SimpleNamespace(iOS15="iOS15"),
        precision=types.SimpleNamespace(FLOAT16="fp16", FLOAT32="fp32"),
        optimize=types.SimpleNamespace(coreml=coreml_opt),
        convert=convert,
    )


@pytest.mark.parametrize(
    ("quantize", "qtype", "precision", "applied"),
    [(False, "int8", "fp32", "float32"), (True, "float16", "fp16", "float16"),
     (True, "int8", "fp32", "int8_weights")],
)
def test_convert_to_coreml_mlprogram_args(
    monkeypatch, tmp_path: Path, quantize, qtype, precision, applied
):
    log: dict = {}
    monkeypatch.setitem(sys.modules, "coremltools", _fake_coremltools(log))
    model = SimpleNet().train()
    out = tmp_path / "m.mlpackage"

    got = deploy_mod._convert_to_coreml(
        model, (1, 3, 32, 32), out, quantize=quantize, quantize_type=qtype
    )

    assert got == applied
    kwargs = log["convert"]
    assert kwargs["convert_to"] == "mlprogram"
    assert kwargs["minimum_deployment_target"] == "iOS15"
    assert kwargs["compute_precision"] == precision
    expected_input = ("TensorType", {"name": "input", "shape": (1, 3, 32, 32)})
    assert kwargs["inputs"] == [expected_input]
    assert log["saved"] == str(out)  # saved straight to the .mlpackage path
    assert ("quantized" in log) == (applied == "int8_weights")
    assert model.training is True


def test_convert_to_coreml_mlmodel_uses_neuralnetwork(monkeypatch, tmp_path: Path):
    log: dict = {}
    monkeypatch.setitem(sys.modules, "coremltools", _fake_coremltools(log))
    out = tmp_path / "m.mlmodel"
    assert deploy_mod._convert_to_coreml(SimpleNet(), (1, 3, 32, 32), out) == "float32"
    assert log["convert"]["convert_to"] == "neuralnetwork"
    assert log["saved"] == str(out)


needs_coreml = pytest.mark.skipif(
    sys.platform != "darwin" or importlib.util.find_spec("coremltools") is None,
    reason="coremltools runs on macOS only",
)


def _coreml_relative_error(path: Path, model: nn.Module) -> float:
    """Run the saved CoreML model and compare it with PyTorch."""
    import coremltools as ct
    import numpy as np

    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        want = model.eval()(x).numpy()
    pred = ct.models.MLModel(str(path)).predict({"input": x.numpy()})
    got = np.asarray(next(iter(pred.values())), dtype=np.float32).reshape(want.shape)
    return float(np.max(np.abs(got - want)) / np.max(np.abs(want)))


@needs_coreml
@pytest.mark.slow
@pytest.mark.parametrize(
    ("quantize", "qtype", "applied", "tolerance"),
    [
        (False, "int8", "float32", 1e-3),
        (True, "float16", "float16", 2e-2),
        (True, "int8", "int8_weights", 1e-1),
    ],
)
def test_real_coreml_mlpackage(tmp_path: Path, quantize, qtype, applied, tolerance):
    torch.manual_seed(0)
    model = SimpleNet().train()
    out = tmp_path / "m.mlpackage"
    result = deploy_to_edge(
        model, "ios", (1, 3, 32, 32), str(out),
        quantize=quantize, quantize_type=qtype,
    )
    assert out.is_dir() and (out / "Manifest.json").exists()
    assert result["quantization"] == applied
    assert result["quantized"] is (applied != "float32")
    assert result["size_mb"] > 0
    assert model.training is True  # model left as it was
    # no ONNX for ios: only the package and its model card
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.json", "m.mlpackage"]
    assert _coreml_relative_error(out, model) < tolerance


@needs_coreml
@pytest.mark.slow
def test_real_coreml_legacy_mlmodel(tmp_path: Path):
    torch.manual_seed(0)
    model = SimpleNet()
    out = tmp_path / "m.mlmodel"
    result = deploy_to_edge(model, "ios", (1, 3, 32, 32), str(out), quantize=False)
    assert out.is_file()
    assert result["quantization"] == "float32"
    assert _coreml_relative_error(out, model) < 1e-3


def test_deploy_to_edge_rejects_invalid_target(tmp_path: Path):
    """Raise ValueError for unsupported deployment target."""
    with pytest.raises(ValueError, match="target must be one of"):
        deploy_to_edge(
            SimpleNet(),
            cast(Any, "invalid"),
            (1, 3, 32, 32),
            str(tmp_path / "x.onnx"),
        )


def test_deploy_to_edge_warns_for_esp32_float16(mocked_pipeline, tmp_path: Path):
    """Warn when ESP32 is used with non-int8 quantization type."""
    with pytest.warns(UserWarning, match="ESP32"):
        deploy_to_edge(
            SimpleNet(),
            "esp32",
            (1, 3, 32, 32),
            str(tmp_path / "esp32.tflite"),
            quantize=True,
            quantize_type="float16",
        )
    assert mocked_pipeline[0]["quantization"] == "float16"


def test_deploy_to_edge_esp32_int8_without_calibration_raises(
    mocked_pipeline, tmp_path: Path
):
    """Microcontroller int8 without calibration data cannot be full int8."""
    with pytest.raises(ValueError, match="calibration_data"):
        deploy_to_edge(
            SimpleNet(), "esp32", (1, 3, 32, 32), str(tmp_path / "m.tflite")
        )
    assert mocked_pipeline == []


def test_deploy_to_edge_esp32_int8_with_calibration_is_full_integer(
    mocked_pipeline, tmp_path: Path
):
    calib = torch.randn(10, 3, 32, 32)
    result = deploy_to_edge(
        SimpleNet(), "esp32", (1, 3, 32, 32), str(tmp_path / "m.tflite"),
        calibration_data=calib,
    )
    kwargs = mocked_pipeline[0]
    assert kwargs["quantization"] == "full_integer"
    assert kwargs["calibration"].shape == (10, 3, 32, 32)
    assert kwargs["int8_io"] is True
    assert result["quantization"] == "full_integer"
    assert result["header_path"].endswith("m.h")
    assert result["tensor_arena_bytes"] == 4096
    assert result["flash_bytes"] == len(b"tflite")
    assert result["fits_flash"] and result["fits_ram"]
    assert "estimated_ram_mb" not in result


def test_deploy_to_edge_android_int8_without_calibration_warns(
    mocked_pipeline, tmp_path: Path
):
    with pytest.warns(UserWarning, match="NOT full"):
        result = deploy_to_edge(
            SimpleNet(), "android", (1, 3, 32, 32), str(tmp_path / "m.tflite")
        )
    assert result["quantization"] == "dynamic_range"


def test_deploy_to_edge_rejects_bad_calibration_shape(mocked_pipeline, tmp_path: Path):
    with pytest.raises(ValueError, match="sample shape"):
        deploy_to_edge(
            SimpleNet(), "esp32", (1, 3, 32, 32), str(tmp_path / "m.tflite"),
            calibration_data=torch.randn(4, 3, 16, 16),
        )


def test_deploy_to_edge_rejects_invalid_quantize_type(tmp_path: Path):
    """Raise ValueError for unsupported quantize type values."""
    with pytest.raises(ValueError, match="quantize_type"):
        deploy_to_edge(
            SimpleNet(),
            "jetson",
            (1, 3, 32, 32),
            str(tmp_path / "q.onnx"),
            quantize_type=cast(Any, "int4"),
        )


def test_deploy_to_edge_rejects_invalid_input_shape(tmp_path: Path):
    """Raise ValueError for invalid deploy input shape."""
    with pytest.raises(ValueError, match="input_shape"):
        deploy_to_edge(SimpleNet(), "jetson", (1,), str(tmp_path / "bad.onnx"))


def test_export_to_onnx_raises_when_onnx_missing(monkeypatch, tmp_path: Path):
    """Raise ImportError when onnx dependency is unavailable."""
    monkeypatch.setitem(sys.modules, "onnx", None)
    with pytest.raises(ImportError, match="onnx is required"):
        deploy_mod._export_to_onnx(SimpleNet(), (1, 3, 32, 32), tmp_path / "m.onnx")


def _onnx_stub():
    return type(
        "OnnxStub",
        (),
        {
            "load": staticmethod(lambda _p: object()),
            "checker": type(
                "Checker", (), {"check_model": staticmethod(lambda _m: None)}
            ),
        },
    )


def test_export_to_onnx_passes_opset_and_single_file(monkeypatch, tmp_path: Path):
    """Use opset 18 and keep weights inside the .onnx file when torch allows."""
    captured: dict[str, Any] = {}

    def fake_export(model, args, path, **kwargs):
        captured.update(kwargs)
        Path(path).write_bytes(b"onnx")

    monkeypatch.setitem(sys.modules, "onnx", _onnx_stub())
    monkeypatch.setattr(torch.onnx, "export", fake_export)
    monkeypatch.setattr(deploy_mod, "_supports_kwarg", lambda _fn, _name: True)

    deploy_mod._export_to_onnx(SimpleNet(), (1, 3, 32, 32), tmp_path / "m.onnx")
    assert captured["opset_version"] == 18
    assert captured["external_data"] is False


def test_export_to_onnx_accepts_dynamic_axes(monkeypatch, tmp_path: Path):
    """Pass dynamic axes through ONNX export and verify checker call."""
    captured: dict[str, object] = {}

    def fake_export(model, args, path, **kwargs):
        captured["dynamic_axes"] = kwargs.get("dynamic_axes")
        Path(path).write_bytes(b"onnx")

    monkeypatch.setitem(sys.modules, "onnx", _onnx_stub())
    monkeypatch.setattr(torch.onnx, "export", fake_export)

    deploy_mod._export_to_onnx(
        SimpleNet(),
        (1, 3, 32, 32),
        tmp_path / "dynamic.onnx",
        dynamic_axes={0: "batch"},
    )
    assert captured["dynamic_axes"] == {"input": {0: "batch"}, "output": {0: "batch"}}


def test_convert_to_coreml_raises_when_dependency_missing(monkeypatch, tmp_path: Path):
    """Raise ImportError when coremltools is unavailable."""
    monkeypatch.setitem(sys.modules, "coremltools", None)
    with pytest.raises(ImportError, match="coremltools is required"):
        deploy_mod._convert_to_coreml(
            SimpleNet(), (1, 3, 32, 32), tmp_path / "x.mlmodel"
        )


def test_get_model_device_for_parameterless_module() -> None:
    """Default helper device to CPU when model has no parameters."""

    class NoParam(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    assert str(deploy_mod._get_model_device(NoParam())) == "cpu"


# ---------------------------------------------------------------------------
# Side effects and real ONNX export (Prompt 4)
# ---------------------------------------------------------------------------

_HAS_ONNX = all(
    importlib.util.find_spec(m) is not None
    for m in ("onnx", "onnxruntime", "onnxscript")
)
needs_onnx = pytest.mark.skipif(not _HAS_ONNX, reason="onnx stack not installed")


class DropoutNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 8)
        self.bn = nn.BatchNorm1d(8)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(8, 3)

    def forward(self, x):
        return self.out(self.drop(torch.relu(self.bn(self.fc(x)))))


def test_export_mode_restores_flags_and_device():
    from torchloop._model_state import export_mode

    model = DropoutNet().train()
    model.bn.eval()  # user froze BN on purpose
    other = "cuda" if torch.cuda.is_available() else "cpu"
    with pytest.raises(RuntimeError, match="boom"):
        with export_mode(model, device=other) as device:
            assert not model.training and not model.bn.training
            assert next(model.parameters()).device.type == device.type
            raise RuntimeError("boom")
    assert model.training and model.fc.training
    assert model.bn.training is False
    assert next(model.parameters()).device.type == "cpu"


@needs_onnx
def test_deploy_jetson_real_onnx_keeps_model_state(tmp_path: Path):
    model = DropoutNet().train()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = deploy_to_edge(model, "jetson", (2, 16), str(tmp_path / "m.onnx"))

    assert model.training is True
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert result["max_abs_error"] < 1e-4
    assert result["quantized"] is False
    # one self-contained file: no .onnx.data, no extra folders
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m.json", "m.onnx"]


class PooledConv1d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, 8, 3, padding=1)
        self.fc = nn.Linear(8, 2)

    def forward(self, x):
        return self.fc(self.conv(x).mean(dim=2))


@needs_onnx
def test_dynamic_time_axis_not_applied_to_pooled_output(tmp_path: Path):
    import onnx

    out = tmp_path / "audio.onnx"
    deploy_to_edge(
        PooledConv1d(), "jetson", (1, 4, 50), str(out),
        dynamic_axes={0: "batch", 2: "time"},
    )
    graph = onnx.load(str(out)).graph

    def dims(value_info):
        shape = value_info.type.tensor_type.shape
        return [d.dim_param or d.dim_value for d in shape.dim]

    in_dims, out_dims = dims(graph.input[0]), dims(graph.output[0])
    assert isinstance(in_dims[2], str)  # dynamic time
    assert len(out_dims) == 2 and out_dims[1] == 2


def test_normalize_dynamic_axes_forms():
    norm = deploy_mod._normalize_dynamic_axes
    assert norm({0: "b", 2: "t"}, 2) == {"input": {0: "b", 2: "t"}, "output": {0: "b"}}
    full = {"input": {0: "b"}, "output": {0: "b"}}
    assert norm(full, 2) == full
    with pytest.raises(ValueError):
        norm({"x": 1}, 2)


@needs_onnx
def test_exporter_real_onnx_keeps_model_state(tmp_path: Path):
    from torchloop import Exporter

    model = DropoutNet().train()
    Exporter(model, (2, 16)).to_onnx(tmp_path / "e.onnx")
    assert model.training is True
    assert sorted(p.name for p in tmp_path.iterdir()) == ["e.onnx"]
