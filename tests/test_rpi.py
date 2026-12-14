"""Tests for Raspberry Pi targets (torchloop.edge.rpi / firmware), Prompt 11."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from torchloop.edge import deploy as deploy_mod
from torchloop.edge import deploy_to_edge, firmware, rpi

# ----------------------------------------------------------------------
# option checks
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("rpi5", "linux"),
        ("rpi", "linux"),
        ("rpi_zero2w", "linux"),
        ("rpi_pico", "pico"),
        ("rpi_pico2", "pico"),
        ("rpi5_hailo", "hailo"),
        ("esp32", None),
    ],
)
def test_kind(target, expected):
    assert rpi.kind(target) == expected


def test_all_pi_targets_are_valid_deploy_targets():
    assert rpi.RPI_TARGETS <= set(deploy_mod.VALID_TARGETS)


def test_32bit_rejects_onnxruntime():
    with pytest.raises(ValueError, match="no 32-bit ARM wheels"):
        rpi.check_linux_options("rpi4", 32, "onnxruntime", True, "int8", False)


def test_32bit_without_calibration_falls_back_to_float():
    with pytest.warns(UserWarning, match="tflite-runtime 2.14"):
        assert (
            rpi.check_linux_options("rpi4", 32, "litert", True, "int8", False) is False
        )
    assert rpi.check_linux_options("rpi4", 32, "litert", True, "int8", True) is True
    assert rpi.check_linux_options("rpi5", 64, "litert", True, "int8", False) is True


def test_bad_linux_options():
    with pytest.raises(ValueError, match="os_bits"):
        rpi.check_linux_options("rpi5", 16, "litert", True, "int8", False)
    with pytest.raises(ValueError, match="runtime"):
        rpi.check_linux_options("rpi5", 64, "tvm", True, "int8", False)


@pytest.mark.parametrize(
    ("shape", "arch", "axes", "match"),
    [
        ((1, 16), "hailo8l", None, "4D"),
        ((1, 3, 8, 8), "hailo9", None, "hailo_arch"),
        ((1, 3, 8, 8), "hailo8", {0: "batch"}, "static"),
    ],
)
def test_hailo_option_errors(shape, arch, axes, match):
    with pytest.raises(ValueError, match=match):
        rpi.check_hailo_options(shape, arch, axes)


def test_pico_without_calibration_raises(tmp_path):
    with pytest.raises(ValueError, match="calibration_data"):
        deploy_to_edge(
            nn.Linear(16, 4), "rpi_pico", (1, 16), str(tmp_path / "m.tflite")
        )


# ----------------------------------------------------------------------
# deploy rules (conversion mocked)
# ----------------------------------------------------------------------


@pytest.fixture
def mocked(monkeypatch):
    calls: list = []

    def fake_export(_model, _shape, output_path, **kwargs):
        calls.append(("onnx", kwargs))
        Path(output_path).write_bytes(b"onnx")

    def fake_convert(onnx_path, output_path, **kwargs):
        calls.append(("tflite", kwargs))
        Path(output_path).write_bytes(b"tflite")
        return {"quantization": kwargs["quantization"], "input_layout": "NC"}

    monkeypatch.setattr(deploy_mod, "_export_to_onnx", fake_export)
    monkeypatch.setattr(deploy_mod, "convert_onnx_to_tflite", fake_convert)
    monkeypatch.setattr(deploy_mod, "verify_onnx", lambda *_a: {"max_abs_error": 0.0})
    return calls


def test_rpi_alias_dynamic_range_without_warning(mocked, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = deploy_to_edge(
            nn.Linear(16, 4), "rpi", (1, 16), str(tmp_path / "m.tflite")
        )
    assert result["quantization"] == "dynamic_range"
    names = {Path(p).name for p in result["bundle_files"]}
    assert {"m.tflite", "m.json", "run_on_pi.py", "requirements-pi.txt"} <= names
    card = json.loads((tmp_path / "m.json").read_text())
    assert card["os_bits"] == 64 and card["runtime"] == "litert"
    assert card["torch_input_shape"] == [1, 16]
    assert "ai-edge-litert" in (tmp_path / "requirements-pi.txt").read_text()


def test_32bit_exports_float32(mocked, tmp_path):
    with pytest.warns(UserWarning, match="32-bit"):
        result = deploy_to_edge(
            nn.Linear(16, 4), "rpi3", (1, 16), str(tmp_path / "m.tflite"), os_bits=32
        )
    assert result["quantization"] == "float32"
    assert "tflite-runtime==2.14.0" in (tmp_path / "requirements-pi.txt").read_text()


def test_onnx_path_means_onnxruntime(mocked, tmp_path):
    result = deploy_to_edge(nn.Linear(16, 4), "rpi5", (1, 16), str(tmp_path / "m.onnx"))
    assert result["format"] == "onnx"
    assert not any(kind == "tflite" for kind, _ in mocked)
    card = json.loads((tmp_path / "m.json").read_text())
    assert card["runtime"] == "onnxruntime" and card["input_layout"] == "NCHW"
    assert "onnxruntime" in (tmp_path / "requirements-pi.txt").read_text()


def test_pico_forces_int8_io(mocked, monkeypatch, tmp_path):
    monkeypatch.setattr(deploy_mod, "_check_mcu_ops", lambda *_a: None)
    monkeypatch.setattr(
        rpi, "write_pico_project", lambda *_a: {"firmware_dir": "fw", "fits_ram": True}
    )
    with pytest.warns(UserWarning, match="int8 input/output"):
        deploy_to_edge(
            nn.Linear(16, 4), "rpi_pico", (1, 16), str(tmp_path / "m.tflite"),
            calibration_data=torch.randn(8, 16), int8_io=False,
        )
    tflite_call = next(kw for kind, kw in mocked if kind == "tflite")
    assert tflite_call["int8_io"] is True


def test_bundle_scripts_use_lf_line_endings(mocked, tmp_path):
    deploy_to_edge(nn.Linear(16, 4), "rpi5", (1, 16), str(tmp_path / "m.tflite"))
    assert b"\r\n" not in (tmp_path / "run_on_pi.py").read_bytes()


# ----------------------------------------------------------------------
# firmware helpers
# ----------------------------------------------------------------------

# Methods of tflite::MicroMutableOpResolver in pico-tflmicro
# (src/tensorflow/lite/micro/micro_mutable_op_resolver.h).
PICO_TFLMICRO_ADD_METHODS = set(
    """AddAbs AddAdd AddAddN AddArgMax AddArgMin AddAveragePool2D AddBatchMatMul
    AddBatchToSpaceNd AddCast AddCeil AddConcatenation AddConv2D AddCos AddCumSum
    AddDepthToSpace AddDepthwiseConv2D AddDequantize AddDiv AddElu AddEqual AddExp
    AddExpandDims AddFill AddFloor AddFloorDiv AddFloorMod AddFullyConnected AddGather
    AddGatherNd AddGreater AddGreaterEqual AddHardSwish AddL2Normalization AddL2Pool2D
    AddLeakyRelu AddLess AddLessEqual AddLog AddLogSoftmax AddLogicalAnd AddLogicalNot
    AddLogicalOr AddLogistic AddMaxPool2D AddMaximum AddMean AddMinimum AddMirrorPad
    AddMul AddNeg AddNotEqual AddPack AddPad AddPadV2 AddPrelu AddQuantize AddReduceMax
    AddRelu AddRelu6 AddReshape AddResizeBilinear AddResizeNearestNeighbor AddRound
    AddRsqrt AddSelectV2 AddShape AddSin AddSlice AddSoftmax AddSpaceToBatchNd
    AddSpaceToDepth AddSplit AddSplitV AddSqrt AddSquare AddSquaredDifference
    AddSqueeze AddStridedSlice AddSub AddSum AddSvdf AddTanh AddTranspose
    AddTransposeConv AddUnidirectionalSequenceLSTM AddUnpack AddZerosLike""".split()
)


def test_resolver_methods_exist_in_tflm():
    missing = set(firmware.TFLM_RESOLVER.values()) - PICO_TFLMICRO_ADD_METHODS
    assert not missing


def test_c_header_round_trip(tmp_path):
    data = bytes(range(256)) * 3 + b"\x01\x02"
    src = tmp_path / "m.tflite"
    src.write_bytes(data)
    header = firmware.write_c_header(src, tmp_path / "m_data.h", comment={"note": "x"})
    text = header.read_text()
    assert firmware.parse_c_array(header) == data
    assert f"g_model_len = {len(data)};" in text
    assert "#ifndef M_DATA_H" in text and "alignas(16)" in text
    assert "// note: x" in text


def test_resolver_lines_and_unsupported():
    ops = ["CONV_2D", "FULLY_CONNECTED", "SOME_NEW_OP"]
    assert firmware.unsupported_tflm_ops(ops) == ["SOME_NEW_OP"]
    assert firmware.resolver_lines(ops) == [
        "  resolver.AddConv2D();",
        "  resolver.AddFullyConnected();",
    ]


def test_tflm_arena_falls_back_to_estimate(monkeypatch):
    monkeypatch.setattr(firmware, "measure_tflm_arena", lambda _p: None)
    monkeypatch.setattr(firmware, "estimate_tensor_arena", lambda _p: 1234)
    assert firmware.tflm_arena("m.tflite") == (1234, "estimate")
    monkeypatch.setattr(firmware, "measure_tflm_arena", lambda _p: 999)
    assert firmware.tflm_arena("m.tflite") == (999, "tflite-micro")


def test_measure_returns_none_without_tflite_micro(monkeypatch):
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert firmware.measure_tflm_arena("m.tflite") is None


def test_templates_have_no_unfilled_placeholders():
    fill: dict[str, str] = {}
    for name in ("pico_main.cpp", "pico_CMakeLists.txt"):
        for key in re.findall(r"(?<!\$ENV)\{([A-Z_]+)\}", rpi._template(name)):
            fill[key] = "1"
    for name in ("pico_main.cpp", "pico_CMakeLists.txt"):
        filled = rpi._fill(rpi._template(name), fill)
        assert not re.findall(r"(?<![$\w])\{[A-Z_]+\}", filled)


def test_templates_are_packaged():
    for name in ("run_on_pi.py", "pico_main.cpp", "pico_CMakeLists.txt"):
        assert rpi._template(name).strip()


def test_hailo_bundle_writes_nhwc_calibration(tmp_path):
    onnx = tmp_path / "net.onnx"
    onnx.write_bytes(b"onnx")
    info = rpi.write_hailo_bundle(onnx, "hailo8l", np.zeros((5, 3, 8, 6), np.float32))
    calib = np.load(tmp_path / "net_calib_set.npy")
    assert calib.shape == (5, 8, 6, 3)
    script = Path(info["hailo_compile_script"])
    text = script.read_text()
    assert "--hw-arch hailo8l" in text and "--calib-set-path" in text
    assert b"\r\n" not in script.read_bytes()  # must run in bash


def test_hailo_bundle_without_calibration_warns(tmp_path):
    onnx = tmp_path / "net.onnx"
    onnx.write_bytes(b"onnx")
    with pytest.warns(UserWarning, match="random calibration"):
        info = rpi.write_hailo_bundle(onnx, "hailo10h", None)
    assert "--use-random-calib-set" in Path(info["hailo_compile_script"]).read_text()


# ----------------------------------------------------------------------
# real exports (no mocks)
# ----------------------------------------------------------------------

HAS_CONVERTER = all(
    importlib.util.find_spec(m) is not None for m in ("onnx2tf", "onnxscript")
)
HAS_ONNX = all(
    importlib.util.find_spec(m) is not None
    for m in ("onnx", "onnxruntime", "onnxscript")
)
HAS_TFLM = importlib.util.find_spec("tflite_micro") is not None
needs_converter = pytest.mark.skipif(not HAS_CONVERTER, reason="onnx2tf not installed")


class _CNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(1, 8, 3, padding=1)
        self.fc = nn.Linear(8 * 8 * 8, 10)

    def forward(self, x):
        x = torch.max_pool2d(torch.relu(self.conv(x)), 4)
        return self.fc(torch.flatten(x, 1))


def _run_on_pi(folder: Path, x: np.ndarray) -> np.ndarray:
    np.save(folder / "x.npy", x)
    subprocess.run(
        [sys.executable, "run_on_pi.py", "--input", "x.npy", "--save", "y.npy"],
        cwd=folder,
        check=True,
        capture_output=True,
    )
    return np.load(folder / "y.npy")


@pytest.mark.slow
@needs_converter
def test_real_rpi5_bundle_runs(tmp_path):
    torch.manual_seed(0)
    model = _CNN().eval()
    calib = torch.randn(50, 1, 32, 32)
    result = deploy_to_edge(
        model,
        "rpi5",
        (1, 1, 32, 32),
        str(tmp_path / "m.tflite"),
        calibration_data=calib,
    )
    names = {Path(p).name for p in result["bundle_files"]}
    assert {
        "m.tflite",
        "m.json",
        "run_on_pi.py",
        "requirements-pi.txt",
        "README-pi.md",
    } <= names
    card = json.loads((tmp_path / "m.json").read_text())
    assert card["input_layout"] == "NHWC" and card["quantization"] == "full_integer"

    y = _run_on_pi(tmp_path, calib[:2].numpy())
    with torch.no_grad():
        ref = model(calib[:2]).numpy()
    assert np.abs(y - ref).max() / np.abs(ref).max() < 0.05


@pytest.mark.slow
@needs_converter
def test_real_rpi_conv1d_layout(tmp_path):
    """Audio-style (N, C, T) input: the model takes NWC; run_on_pi.py must transpose."""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv1d(4, 8, 3, padding=1), nn.ReLU(), nn.Flatten(), nn.Linear(8 * 20, 3)
    ).eval()
    result = deploy_to_edge(
        model, "rpi4", (1, 4, 20), str(tmp_path / "a.tflite"), quantize=False
    )
    assert result["input_layout"] == "NWC"
    x = np.random.default_rng(0).standard_normal((2, 4, 20)).astype(np.float32)
    y = _run_on_pi(tmp_path, x)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    assert np.abs(y - ref).max() < 1e-3


@pytest.mark.slow
@needs_converter
def test_real_int8_inside_float_io(tmp_path):
    """N8: int8_io=False gives int8 weights/activations with float input/output."""
    torch.manual_seed(0)
    model = _CNN().eval()
    result = deploy_to_edge(
        model, "rpi5", (1, 1, 32, 32), str(tmp_path / "m.tflite"),
        calibration_data=torch.randn(50, 1, 32, 32), int8_io=False,
    )
    assert result["quantization"] == "full_integer"
    assert result["input_dtype"] == "float32" and result["output_dtype"] == "float32"
    assert result["relative_error"] < 0.05


@pytest.mark.slow
@needs_converter
def test_real_export_is_quiet(tmp_path, capfd):
    """N9: onnx2tf progress bars and torch.onnx steps don't reach the console."""
    deploy_to_edge(
        nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4)),
        "esp32", (1, 16), str(tmp_path / "m.tflite"),
        calibration_data=torch.randn(32, 16),
    )
    out, err = capfd.readouterr()
    assert len(out) + len(err) < 2000, (out[-500:], err[-500:])


@pytest.mark.slow
@needs_converter
def test_real_pico_project(tmp_path):
    torch.manual_seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # must fit, no warnings
        result = deploy_to_edge(
            _CNN().eval(),
            "rpi_pico",
            (1, 1, 32, 32),
            str(tmp_path / "m.tflite"),
            calibration_data=torch.randn(50, 1, 32, 32),
        )
    project = Path(result["firmware_dir"])
    assert {p.name for p in project.iterdir()} >= {
        "main.cpp",
        "CMakeLists.txt",
        "README-pico.md",
        "m_model_data.h",
    }
    main = (project / "main.cpp").read_text()
    assert "resolver.AddConv2D();" in main and "resolver.AddFullyConnected();" in main
    assert not re.findall(r"(?<![$\w])\{[A-Z_]+\}", main)
    assert b"\r\n" not in (project / "CMakeLists.txt").read_bytes()
    assert result["fits_ram"] and result["fits_flash"]
    assert result["arena_source"] == ("tflite-micro" if HAS_TFLM else "estimate")
    assert 1024 < result["tensor_arena_bytes"] < 64 * 1024
    assert result["input_dtype"] == "int8" and result["output_dtype"] == "int8"


@pytest.mark.slow
@pytest.mark.skipif(not HAS_ONNX, reason="onnx stack not installed")
def test_real_hailo_bundle(tmp_path):
    import onnx

    torch.manual_seed(0)
    model = _CNN().eval()
    result = deploy_to_edge(
        model, "rpi5_hailo", (1, 1, 32, 32), str(tmp_path / "net.onnx"),
        calibration_data=torch.randn(16, 1, 32, 32), hailo_arch="hailo8",
    )
    assert result["quantized"] is False and result["format"] == "onnx"
    proto = onnx.load(str(tmp_path / "net.onnx"))
    versions = [o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")]
    assert max(versions) == 17
    assert result["max_abs_error"] < 1e-4
    assert np.load(tmp_path / "net_calib_set.npy").shape == (16, 32, 32, 1)
    assert "--hw-arch hailo8" in Path(result["hailo_compile_script"]).read_text()


@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_TFLM and HAS_CONVERTER), reason="tflite-micro not installed"
)
def test_estimate_is_not_below_measured(tmp_path):
    torch.manual_seed(0)
    result = deploy_to_edge(
        _CNN().eval(),
        "rpi_pico2",
        (1, 1, 32, 32),
        str(tmp_path / "m.tflite"),
        calibration_data=torch.randn(50, 1, 32, 32),
    )
    path = Path(result["artifact_path"])
    measured = firmware.measure_tflm_arena(path)
    assert measured is not None
    assert firmware.estimate_tensor_arena(path) >= measured
