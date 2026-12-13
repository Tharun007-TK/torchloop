"""Operator compatibility checks before and after TFLite conversion."""
# pyright: reportMissingImports=false

from __future__ import annotations

import json
import re
import tempfile
import warnings
from importlib import import_module
from pathlib import Path
from typing import Any

import torch

# Builtin ops TensorFlow Lite Micro supports with int8 kernels (the common
# set across ESP-NN / CMSIS-NN ports).
TFLM_INT8_OPS = frozenset(
    {
        "CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "MAX_POOL_2D",
        "AVERAGE_POOL_2D", "RESHAPE", "SOFTMAX", "ADD", "MUL", "MEAN", "PAD",
        "CONCATENATION", "RELU", "RELU6", "LOGISTIC", "TANH", "QUANTIZE",
        "DEQUANTIZE",
    }
)


def check_ops(
    model: torch.nn.Module,
    input_shape: tuple[int, ...],
    target: str = "esp32",
) -> dict[str, Any]:
    """List the ONNX ops of ``model`` the TFLite converter cannot handle.

    Exports ONNX to a temp folder and asks onnx2tf (>= 2) for its op coverage
    report. Returns ``{"supported": [op types], "unsupported": [{"onnx_op",
    "node", "module", "reason"}]}``, where ``module`` is the PyTorch module
    that produced the node (e.g. ``"encoder.conv1 (Conv2d)"``) when known.
    """
    from torchloop.edge.deploy import _export_to_onnx

    with tempfile.TemporaryDirectory(prefix="torchloop_ops_") as tmp:
        onnx_path = Path(tmp) / "model.onnx"
        _export_to_onnx(model, input_shape, onnx_path)
        result = check_onnx_ops(onnx_path)
    result["target"] = target
    return result


def check_onnx_ops(onnx_path: str | Path) -> dict[str, Any]:
    """Op coverage of an ONNX file for onnx2tf's TensorFlow-free converter."""
    from torchloop.edge.tflite import _run_onnx2tf, onnx2tf_major_version

    if (onnx2tf_major_version() or 0) < 2:
        raise RuntimeError("check_ops needs onnx2tf>=2 (Python 3.12+)")
    onnx_path = Path(onnx_path).resolve()  # onnx2tf runs in a temp cwd
    with tempfile.TemporaryDirectory(prefix="torchloop_cov_") as tmp:
        work = Path(tmp)
        out_dir = work / "out"
        error: Exception | None = None
        try:
            _run_onnx2tf(
                work,
                input_onnx_file_path=str(onnx_path),
                output_folder_path=str(out_dir),
                tflite_backend="flatbuffer_direct",
                report_op_coverage=True,
            )
        except Exception as exc:  # the report is written before lowering fails
            error = exc
        reports = sorted(out_dir.glob("*_op_coverage_report.json"))
        if not reports:
            if error is not None:
                raise error
            raise RuntimeError("onnx2tf did not write an op coverage report")
        report = json.loads(reports[0].read_text(encoding="utf-8"))
    return _parse_coverage(report, _node_modules(onnx_path))


def _parse_coverage(report: dict[str, Any], modules: dict[str, str]) -> dict[str, Any]:
    unsupported = [
        {
            "onnx_op": issue.get("onnx_op"),
            "node": issue.get("node_name"),
            "module": modules.get(str(issue.get("node_name"))),
            "reason": issue.get("message") or issue.get("reason_code", "unknown"),
        }
        for issue in report.get("unsupported_nodes", [])
    ]
    return {
        "supported": sorted(report.get("graph_supported_ops", [])),
        "unsupported": unsupported,
    }


def _node_modules(onnx_path: Path) -> dict[str, str]:
    """Map ONNX node names to the PyTorch module path that produced them."""
    try:
        onnx = import_module("onnx")
        graph = onnx.load(str(onnx_path), load_external_data=False).graph
    except Exception:
        return {}
    mapping: dict[str, str] = {}
    for node in graph.node:
        module = module_for_node(
            node.name, {m.key: m.value for m in node.metadata_props}
        )
        if module:
            mapping[node.name] = module
    return mapping


def module_for_node(name: str, metadata: dict[str, str]) -> str | None:
    """PyTorch module for an ONNX node.

    The torch>=2.9 exporter records ``namespace`` metadata like
    ``": M/encoder: Enc/encoder.conv1: torch.nn.Conv2d/conv2d: aten.conv2d"``;
    the older exporter names nodes ``/encoder/conv1/Conv``.
    """
    namespace = metadata.get("namespace")
    if namespace:
        found = None
        for segment in namespace.split("/"):
            path, _, kind = segment.partition(": ")
            if path and kind and not kind.startswith("aten."):
                found = f"{path} ({kind.rsplit('.', 1)[-1]})"
        if found:
            return found
    if name.startswith("/"):
        parts = [p for p in name.split("/") if p]
        if len(parts) > 1:
            return ".".join(parts[:-1])
    return None


def tflite_ops(tflite_path: str | Path) -> list[str]:
    """Builtin op names used by a ``.tflite`` model, in execution order."""
    from torchloop.edge.tflite import load_interpreter

    interp = load_interpreter(tflite_path, no_default_delegates=True)
    return [str(op["op_name"]) for op in interp._get_ops_details()]


def check_tflm_ops(tflite_path: str | Path, warn: bool = True) -> list[str]:
    """Ops in the model outside the TFLite Micro int8 set; warns if any."""
    outside = sorted(
        {op for op in tflite_ops(tflite_path) if op.upper() not in TFLM_INT8_OPS}
    )
    if warn and outside:
        warnings.warn(
            "The model uses ops that TensorFlow Lite Micro may not support with "
            f"int8 kernels: {', '.join(outside)}. Check your TFLM / ESP-NN / "
            "CMSIS-NN version, or replace the layers that produce them.",
            UserWarning,
            stacklevel=3,
        )
    return outside


def format_unsupported(unsupported: list[dict[str, Any]]) -> str:
    lines = []
    for item in unsupported:
        where = item.get("module") or item.get("node")
        reason = re.sub(r"\s+", " ", str(item.get("reason", "")))[:160]
        lines.append(f"  - {item.get('onnx_op')} in {where}: {reason}")
    return "\n".join(lines)


__all__ = [
    "TFLM_INT8_OPS",
    "check_ops",
    "check_onnx_ops",
    "check_tflm_ops",
    "module_for_node",
    "tflite_ops",
]
