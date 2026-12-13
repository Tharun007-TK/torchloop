"""Edge deployment helpers for ONNX, TFLite, and CoreML."""
# pyright: reportMissingImports=false

from __future__ import annotations

import datetime
import inspect
import json
import logging
import shutil
import warnings
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np
import torch

from torchloop._model_state import export_mode, model_device
from torchloop.edge.firmware import (
    DEVICE_PROFILES,
    check_device_budget,
    estimate_tensor_arena,
    to_c_array,
)
from torchloop.edge.ops import check_onnx_ops, check_tflm_ops, format_unsupported
from torchloop.edge.tflite import (
    MCU_TARGETS,
    calibration_array,
    convert_onnx_to_tflite,
    onnx2tf_major_version,
    tensorflow_available,
)

DEFAULT_OPSET = 18
VALID_TARGETS = ("esp32", "rpi", "jetson", "android", "ios")

logger = logging.getLogger("torchloop")

DynamicAxes = Dict[Any, Any]


def deploy_to_edge(
    model: torch.nn.Module,
    target: Literal["esp32", "rpi", "jetson", "android", "ios"],
    input_shape: tuple[int, ...],
    output_path: str,
    quantize: bool = True,
    quantize_type: Literal["int8", "float16"] = "int8",
    dynamic_axes: Optional[DynamicAxes] = None,
    calibration_data: Any = None,
    int8_io: bool = True,
    tflite_backend: Literal["auto", "direct", "tensorflow"] = "auto",
    opset: int = DEFAULT_OPSET,
    class_names: Optional[list[str]] = None,
    normalization: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Deploy a PyTorch model to an edge-oriented artifact format.

    Args:
        model: Model instance to export.
        target: Target platform.
        input_shape: Model input shape, like ``(1, 3, 224, 224)``.
        output_path: Output path for final artifact.
        quantize: Whether to apply quantization where supported.
        quantize_type: ``"int8"`` or ``"float16"``.
        dynamic_axes: Optional ONNX dynamic axes: either ``{axis: name}``
            (applied to the input, and to the output for the axes it has) or
            the full torch form ``{"input": {...}, "output": {...}}``.
        calibration_data: Representative inputs for full-int8 quantization: a
            Tensor, ndarray, DataLoader or iterable of batches (inputs only are
            used from ``(x, y)`` tuples). Up to 200 samples are used. Required
            for microcontroller targets (esp32) with int8.
        int8_io: With full-int8, make the model input/output int8 too (what
            TensorFlow Lite Micro expects).
        tflite_backend: ``"auto"``, ``"direct"`` (onnx2tf>=2, no TensorFlow) or
            ``"tensorflow"``.
        opset: ONNX opset version (default 18).
        class_names: Optional class names, stored in the model card.
        normalization: Optional input normalization, e.g.
            ``{"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}``,
            stored in the model card so firmware can apply it.

    Next to the artifact, a model card ``<name>.json`` records everything the
    firmware / app side needs (shapes, layout, dtypes, scales, zero points).

    The model is not modified: its training flag and device are restored.

    Returns:
        What was really produced: artifact path and format, the quantization
        actually applied, the TFLite backend and input layout, input/output
        dtype, shape, scale and zero point, and the error against PyTorch.

    Raises:
        ValueError: If configuration is invalid.
    """
    if target not in VALID_TARGETS:
        raise ValueError("target must be one of esp32, rpi, jetson, android, ios")
    if len(input_shape) < 2:
        raise ValueError("input_shape must contain at least batch and feature dims")
    if quantize_type not in {"int8", "float16"}:
        raise ValueError("quantize_type must be 'int8' or 'float16'")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    onnx_path = output.with_suffix(".onnx")
    if output.suffix == ".onnx":
        onnx_path = output

    wants_tflite = target in {"esp32", "android"} or (
        target == "rpi" and output.suffix != ".onnx"
    )

    calibration = None
    quantization = "float32"
    if wants_tflite:
        if target == "esp32" and quantize_type != "int8":
            warnings.warn(
                "ESP32 is typically best with int8 quantization.",
                UserWarning,
                stacklevel=2,
            )
        if calibration_data is not None:
            calibration = calibration_array(calibration_data, input_shape)
        quantization = _resolve_quantization(
            target, quantize, quantize_type, calibration is not None
        )

    if target != "ios":  # CoreML converts from TorchScript; ONNX is unused
        _export_to_onnx(
            model, input_shape, onnx_path, dynamic_axes=dynamic_axes, opset=opset
        )

    result: Dict[str, Any] = {"target": target}
    if wants_tflite:
        artifact_path = (
            output if output.suffix == ".tflite" else output.with_suffix(".tflite")
        )
        if target in MCU_TARGETS:
            _check_mcu_ops(onnx_path, tflite_backend)
        result.update(
            convert_onnx_to_tflite(
                onnx_path,
                artifact_path,
                quantization=quantization,  # type: ignore[arg-type]
                calibration=calibration,
                int8_io=int8_io,
                backend=tflite_backend,
                reference_fn=_reference_fn(model),
                input_shape=input_shape,
            )
        )
        artifact_format = "tflite"
    elif target == "ios":
        artifact_path = (
            output if output.suffix in {".mlpackage", ".mlmodel"}
            else output.with_suffix(".mlpackage")
        )
        applied = _convert_to_coreml(
            model, input_shape, artifact_path,
            quantize=quantize, quantize_type=quantize_type,
        )
        artifact_format = "coreml"
        result.update(quantization=applied, quantized=applied != "float32")
    else:  # jetson, or rpi with an .onnx path
        artifact_path = onnx_path
        artifact_format = "onnx"
        result.update(quantization="float32", quantized=False)
        result.update(verify_onnx(onnx_path, model, input_shape))

    size_bytes = _path_size(artifact_path)
    result.update(
        artifact_path=str(artifact_path),
        format=artifact_format,
        size_mb=round(size_bytes / (1024 * 1024), 4),
        quantize_type=quantize_type,
    )
    if target in MCU_TARGETS:
        # Firmware needs the model as a C array and the tensor arena size.
        arena = estimate_tensor_arena(artifact_path)
        result.update(
            header_path=str(to_c_array(artifact_path)),
            flash_bytes=size_bytes,
            arena_bytes=arena,
            tensor_arena_bytes=arena,
        )
        if target in DEVICE_PROFILES:
            result.update(check_device_budget(target, size_bytes, arena))
        result["tflm_unsupported_ops"] = check_tflm_ops(artifact_path)
    result["model_card_path"] = str(
        write_model_card(
            artifact_path, result, input_shape, class_names, normalization
        )
    )
    return result


def _check_mcu_ops(onnx_path: Path, backend: str) -> None:
    """Fail early, naming the PyTorch layers, if the converter cannot lower ops.

    Skipped when the TensorFlow backend will (or may, as a fallback) be used,
    since it supports a different op set.
    """
    if (onnx2tf_major_version() or 0) < 2 or backend == "tensorflow":
        return
    if backend == "auto" and tensorflow_available():
        return
    try:
        coverage = check_onnx_ops(onnx_path)
    except Exception as exc:  # the check is advisory; conversion reports errors
        logger.debug("op coverage check failed: %s", exc)
        return
    if coverage["unsupported"]:
        raise ValueError(
            "These layers cannot be converted to TFLite:\n"
            + format_unsupported(coverage["unsupported"])
            + "\nReplace them, or install the TensorFlow backend: "
            "pip install 'torchloop[tensorflow]'"
        )


_CARD_KEYS = (
    "target", "format", "quantization", "quantized", "tflite_backend",
    "input_layout", "input_dtype", "output_dtype", "input_shape", "output_shape",
    "input_scale", "input_zero_point", "output_scale", "output_zero_point",
    "max_abs_error", "relative_error", "size_mb", "flash_bytes",
    "tensor_arena_bytes",
)


def write_model_card(
    artifact_path: Path,
    result: Dict[str, Any],
    input_shape: tuple[int, ...],
    class_names: Optional[list[str]] = None,
    normalization: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write ``<artifact>.json`` describing how to feed and read the model."""
    from torchloop import __version__

    card: Dict[str, Any] = {
        "artifact": Path(artifact_path).name,
        "model_input_shape": list(input_shape),
    }
    card.update({k: result[k] for k in _CARD_KEYS if k in result})
    card.update(
        class_names=list(class_names) if class_names is not None else None,
        normalization=normalization,
        torchloop_version=__version__,
        created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
    )
    path = Path(artifact_path).with_suffix(".json")
    path.write_text(json.dumps(card, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _resolve_quantization(
    target: str,
    quantize: bool,
    quantize_type: str,
    has_calibration: bool,
) -> str:
    """Pick the TFLite quantization that can really be applied."""
    if not quantize:
        return "float32"
    if quantize_type == "float16":
        return "float16"
    if has_calibration:
        return "full_integer"
    if target in MCU_TARGETS:
        raise ValueError(
            f"int8 for {target} needs calibration_data. Microcontrollers run "
            "TensorFlow Lite Micro, which needs int8 activations and int8 "
            "input/output; those scales come from running real samples through "
            "the model. Pass calibration_data= (a Tensor, ndarray or DataLoader "
            "with ~100-200 typical inputs)."
        )
    warnings.warn(
        "quantize_type='int8' without calibration_data gives dynamic-range "
        "quantization (int8 weights, float32 activations and I/O), NOT full "
        "int8. Pass calibration_data= for full-integer quantization.",
        UserWarning,
        stacklevel=3,
    )
    return "dynamic_range"


def _reference_fn(model: torch.nn.Module) -> Any:
    """Return a function that runs ``model`` on a numpy batch (PyTorch layout)."""

    def run(batch: np.ndarray) -> np.ndarray:
        with export_mode(model) as device, torch.no_grad():
            out = model(torch.from_numpy(np.ascontiguousarray(batch)).to(device))
        return _first_output(out).detach().float().cpu().numpy()

    return run


def _export_to_onnx(
    model: torch.nn.Module,
    input_shape: tuple[int, ...],
    output_path: Path,
    dynamic_axes: Optional[DynamicAxes] = None,
    opset: int = DEFAULT_OPSET,
) -> None:
    """Export a model to a single self-contained ONNX file.

    The model's training flag and device are left as they were.
    """
    try:
        onnx = import_module("onnx")  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "onnx is required. Reinstall torchloop: "
            "pip install --force-reinstall torchloop"
        ) from exc

    with export_mode(model) as device:
        dummy_input = torch.randn(*input_shape, device=device)
        axes = None
        if dynamic_axes is not None:
            with torch.no_grad():
                output_rank = _first_output(model(dummy_input)).dim()
            axes = _normalize_dynamic_axes(dynamic_axes, output_rank)

        kwargs: Dict[str, Any] = {
            "input_names": ["input"],
            "output_names": ["output"],
            "dynamic_axes": axes,
            "opset_version": opset,
            # the torch>=2.9 exporter prints emoji progress lines, which crash
            # on Windows consoles that are not UTF-8
            "verbose": False,
        }
        if _supports_kwarg(torch.onnx.export, "external_data"):
            # torch>=2.9 otherwise writes weights to a separate <name>.onnx.data
            kwargs["external_data"] = False
        torch.onnx.export(model, (dummy_input,), str(output_path), **kwargs)

    model_onnx = onnx.load(str(output_path))
    onnx.checker.check_model(model_onnx)
    logger.info("ONNX export verified -> %s", output_path)


def _normalize_dynamic_axes(
    dynamic_axes: DynamicAxes,
    output_rank: int,
) -> Dict[str, Dict[int, str]]:
    """Turn ``{axis: name}`` into the torch ``{"input": .., "output": ..}`` form.

    Axes are applied to the output only if the output has them (a model that
    pools over a dynamic time axis has no time axis in its output).
    """
    if set(dynamic_axes) <= {"input", "output"}:
        return {k: dict(v) for k, v in dynamic_axes.items()}
    if not all(isinstance(k, int) for k in dynamic_axes):
        raise ValueError(
            "dynamic_axes must be {axis: name} or {'input': {...}, 'output': {...}}"
        )
    axes: Dict[str, Dict[int, str]] = {"input": dict(dynamic_axes)}
    output_axes = {a: n for a, n in dynamic_axes.items() if a < output_rank}
    if output_axes:
        axes["output"] = output_axes
    return axes


def _first_output(out: Any) -> torch.Tensor:
    if isinstance(out, (tuple, list)):
        return out[0]
    if isinstance(out, dict):
        return next(iter(out.values()))
    return out


def verify_onnx(
    onnx_path: Path,
    model: torch.nn.Module,
    input_shape: tuple[int, ...],
) -> Dict[str, float]:
    """Run the ONNX file with onnxruntime and compare against PyTorch."""
    ort = import_module("onnxruntime")  # pyright: ignore[reportMissingImports]
    x = np.random.default_rng(0).standard_normal(input_shape).astype(np.float32)
    session = ort.InferenceSession(
        str(onnx_path), providers=["CPUExecutionProvider"]
    )
    got = session.run(None, {session.get_inputs()[0].name: x})[0]
    want = _reference_fn(model)(x)
    err = float(np.max(np.abs(got - want)))
    rel = err / max(float(np.max(np.abs(want))), 1e-12)
    if rel > 1e-3:
        warnings.warn(
            f"ONNX output differs from PyTorch by {rel:.2%} of the output range.",
            UserWarning,
            stacklevel=3,
        )
    return {"max_abs_error": err, "relative_error": rel}


def _supports_kwarg(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _convert_to_coreml(
    model: torch.nn.Module,
    input_shape: tuple[int, ...],
    output_path: Path,
    quantize: bool = False,
    quantize_type: str = "int8",
) -> str:
    """Convert a PyTorch model to CoreML.

    ``.mlpackage`` -> ML Program (iOS 15+); ``.mlmodel`` -> legacy neural
    network. Returns the quantization applied: ``float32``, ``float16`` or
    ``int8_weights``.
    """
    try:
        ct = import_module("coremltools")  # pyright: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError(
            "coremltools is required for the ios target, and it is only "
            "installed on macOS."
        ) from exc

    with export_mode(model, device="cpu"), torch.no_grad():
        traced = torch.jit.trace(model, torch.randn(*input_shape))

    inputs = [ct.TensorType(name="input", shape=tuple(input_shape))]
    applied = "float32"
    if output_path.suffix == ".mlmodel":
        mlmodel = ct.convert(traced, inputs=inputs, convert_to="neuralnetwork")
        if quantize:
            qutils = import_module(
                "coremltools.models.neural_network.quantization_utils"
            )
            nbits = 16 if quantize_type == "float16" else 8
            mlmodel = qutils.quantize_weights(mlmodel, nbits=nbits)
            applied = "float16" if nbits == 16 else "int8_weights"
    else:
        kwargs: Dict[str, Any] = {
            "convert_to": "mlprogram",
            "minimum_deployment_target": ct.target.iOS15,
            "compute_precision": ct.precision.FLOAT32,
        }
        if quantize and quantize_type == "float16":
            kwargs["compute_precision"] = ct.precision.FLOAT16
            applied = "float16"
        mlmodel = ct.convert(traced, inputs=inputs, **kwargs)
        if quantize and quantize_type == "int8":
            opt = ct.optimize.coreml
            config = opt.OptimizationConfig(
                global_config=opt.OpLinearQuantizerConfig(
                    mode="linear_symmetric", dtype="int8"
                )
            )
            mlmodel = opt.linear_quantize_weights(mlmodel, config=config)
            applied = "int8_weights"

    if output_path.exists():
        if output_path.is_dir():
            shutil.rmtree(output_path)
        else:
            output_path.unlink()
    mlmodel.save(str(output_path))
    return applied


def _path_size(path: Path) -> int:
    """Size in bytes of a file, or of all files inside a folder (.mlpackage)."""
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return path.stat().st_size


def _get_model_device(model: torch.nn.Module) -> torch.device:
    """Return the model device or CPU for parameterless models."""
    return model_device(model)
