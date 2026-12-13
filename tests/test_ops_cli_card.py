"""Tests for Prompt 9: op checks, `torchloop doctor` and model cards."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from torchloop.edge import deploy as deploy_mod
from torchloop.edge import ops
from torchloop.edge import tflite as tfl

SRC = Path(__file__).resolve().parents[1] / "src"


class Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(1, 4, 3), nn.ReLU())
        self.head = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x).mean((2, 3)))


# ---------------------------------------------------------------------------
# op coverage
# ---------------------------------------------------------------------------


def test_module_for_node_from_namespace_and_legacy_names() -> None:
    ns = (
        ": __main__.M/encoder: __main__.Enc/encoder.conv1: "
        "torch.nn.modules.conv.Conv2d/conv2d: aten.conv2d.default"
    )
    found = ops.module_for_node("node_conv2d", {"namespace": ns})
    assert found == "encoder.conv1 (Conv2d)"
    assert ops.module_for_node("/encoder/conv1/Conv", {}) == "encoder.conv1"
    assert ops.module_for_node("node_mean", {}) is None


def _fake_report(monkeypatch: pytest.MonkeyPatch, unsupported: list, raise_after: bool):
    monkeypatch.setattr(tfl, "onnx2tf_major_version", lambda: 2)

    def fake_run(work, **kwargs):
        assert kwargs["report_op_coverage"] is True
        out = Path(kwargs["output_folder_path"])
        out.mkdir(parents=True)
        report = {
            "graph_supported_ops": ["Gemm", "Conv"],
            "unsupported_nodes": unsupported,
        }
        (out / "model_op_coverage_report.json").write_text(json.dumps(report))
        if raise_after:
            raise RuntimeError("lowering failed")

    monkeypatch.setattr(tfl, "_run_onnx2tf", fake_run)


def test_check_onnx_ops_parses_report(monkeypatch, tmp_path) -> None:
    unsupported = [{"node_name": "/encoder/fft/DFT", "onnx_op": "DFT",
                    "reason_code": "unsupported_op", "message": "DFT is not supported"}]
    _fake_report(monkeypatch, unsupported, raise_after=True)
    monkeypatch.setattr(
        ops, "_node_modules", lambda _p: {"/encoder/fft/DFT": "encoder.fft"}
    )
    res = ops.check_onnx_ops(tmp_path / "m.onnx")
    assert res["supported"] == ["Conv", "Gemm"]
    assert res["unsupported"] == [{"onnx_op": "DFT", "node": "/encoder/fft/DFT",
                                   "module": "encoder.fft",
                                   "reason": "DFT is not supported"}]


def test_check_ops_exports_model(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_report(monkeypatch, [], raise_after=False)
    monkeypatch.setattr(
        deploy_mod, "_export_to_onnx",
        lambda _m, _s, path, **_k: Path(path).write_bytes(b"onnx"),
    )
    res = ops.check_ops(Net(), (1, 1, 8, 8), target="esp32")
    assert res["unsupported"] == [] and res["target"] == "esp32"


def test_check_ops_needs_onnx2tf_2(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(tfl, "onnx2tf_major_version", lambda: 1)
    with pytest.raises(RuntimeError, match="onnx2tf>=2"):
        ops.check_onnx_ops(tmp_path / "m.onnx")


def test_deploy_raises_listing_unsupported_layers(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(deploy_mod, "onnx2tf_major_version", lambda: 2)
    monkeypatch.setattr(deploy_mod, "tensorflow_available", lambda: False)
    monkeypatch.setattr(
        deploy_mod, "check_onnx_ops",
        lambda _p: {"supported": [], "unsupported": [
            {"onnx_op": "DFT", "node": "n", "module": "encoder.fft (FFT)",
             "reason": "not supported"}]},
    )
    with pytest.raises(ValueError, match=r"DFT in encoder\.fft \(FFT\)"):
        deploy_mod._check_mcu_ops(tmp_path / "m.onnx", "auto")
    # with TensorFlow available the fallback backend gets its chance instead
    monkeypatch.setattr(deploy_mod, "tensorflow_available", lambda: True)
    deploy_mod._check_mcu_ops(tmp_path / "m.onnx", "auto")


def test_check_tflm_ops_warns_outside_set(monkeypatch) -> None:
    used = ["FULLY_CONNECTED", "GELU", "SIGN"]
    monkeypatch.setattr(ops, "tflite_ops", lambda _p: used)
    with pytest.warns(UserWarning, match="GELU, SIGN"):
        assert ops.check_tflm_ops("m.tflite") == ["GELU", "SIGN"]
    monkeypatch.setattr(ops, "tflite_ops", lambda _p: ["CONV_2D", "QUANTIZE"])
    assert ops.check_tflm_ops("m.tflite") == []


# ---------------------------------------------------------------------------
# doctor
# ---------------------------------------------------------------------------


def test_doctor_cli_subprocess() -> None:
    env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONIOENCODING="utf-8")
    out = subprocess.run(
        [sys.executable, "-m", "torchloop.cli", "doctor"],
        capture_output=True, text=True, env=env, check=True,
    ).stdout
    for key in ("python", "torchloop", "torch", "onnx2tf", "tensorflow",
                "tflite_backend_auto", "coreml_supported"):
        assert key in out


def test_doctor_dict() -> None:
    import torchloop

    info = torchloop.doctor()
    assert info["torchloop"] == torchloop.__version__
    assert info["coreml_supported"] == (
        sys.platform == "darwin" and info["coremltools"] is not None
    )
    assert "tflite_backend_auto" in info


def test_cli_without_command_prints_help(capsys) -> None:
    from torchloop.cli import main

    assert main([]) == 1
    assert "doctor" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# model card
# ---------------------------------------------------------------------------


def test_model_card_written(tmp_path) -> None:
    art = tmp_path / "kws.tflite"
    art.write_bytes(b"x")
    result = {"target": "esp32", "format": "tflite", "quantization": "full_integer",
              "input_dtype": "int8", "input_scale": 0.02, "input_zero_point": -3,
              "input_layout": "NHWC", "relative_error": 0.01, "unrelated": 1}
    path = deploy_mod.write_model_card(
        art, result, (1, 1, 49, 10), class_names=["yes", "no"],
        normalization={"mean": [0.5], "std": [0.25]},
    )
    card = json.loads(path.read_text())
    assert path == tmp_path / "kws.json"
    assert card["input_zero_point"] == -3 and card["input_layout"] == "NHWC"
    assert card["class_names"] == ["yes", "no"]
    assert card["normalization"] == {"mean": [0.5], "std": [0.25]}
    assert card["model_input_shape"] == [1, 1, 49, 10]
    assert "unrelated" not in card
    assert card["torchloop_version"] and card["created_at"]


def test_deploy_returns_model_card_path(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        deploy_mod, "_export_to_onnx",
        lambda _m, _s, path, **_k: Path(path).write_bytes(b"onnx"),
    )
    monkeypatch.setattr(deploy_mod, "verify_onnx", lambda *_a: {"max_abs_error": 0.0})
    res = deploy_mod.deploy_to_edge(
        Net(), "jetson", (1, 1, 8, 8), str(tmp_path / "m.onnx"), class_names=["a", "b"]
    )
    card = json.loads(Path(res["model_card_path"]).read_text())
    assert card["class_names"] == ["a", "b"] and card["format"] == "onnx"
