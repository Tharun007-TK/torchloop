"""
torchloop.exporter
------------------
PyTorch → ONNX → TFLite in one place.

Usage:
    from torchloop import Exporter

    exp = Exporter(model, input_shape=(1, 3, 224, 224))
    exp.to_onnx("model.onnx")
    exp.to_tflite("model.tflite", quantize=True, calibration_data=calib_loader)
"""
# pyright: reportMissingImports=false

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Literal, Optional

import torch
import torch.nn as nn

from torchloop.edge.deploy import (
    DEFAULT_OPSET,
    _export_to_onnx,
    _reference_fn,
)
from torchloop.edge.tflite import calibration_array, convert_onnx_to_tflite

logger = logging.getLogger("torchloop")


class Exporter:
    """
    Handles model export from PyTorch to ONNX and TFLite.

    Args:
        model: Trained nn.Module. It is not modified: its training
                flag and device are restored after every export.
        input_shape: Tuple describing one input batch e.g. (1, 3, 224, 224).
        device: Device to run the dummy forward pass on (default: cpu).
    """

    def __init__(
        self,
        model: nn.Module,
        input_shape: tuple,
        device: Optional[str] = None,
    ):
        self.device = device or "cpu"
        self.model = model
        self.input_shape = tuple(input_shape)
        self._dummy = torch.randn(*input_shape)
        self.last_result: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def to_onnx(
        self,
        path: str | Path,
        opset: int = DEFAULT_OPSET,
        dynamic_batch: bool = True,
    ) -> Path:
        """
        Export model to a single self-contained ONNX file.

        Args:
            path: Output .onnx file path.
            opset: ONNX opset version (default 18).
            dynamic_batch: Make the batch dimension dynamic.

        Returns:
            Path to the exported file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _export_to_onnx(
            self.model,
            self.input_shape,
            path,
            dynamic_axes={0: "batch_size"} if dynamic_batch else None,
            opset=opset,
        )
        logger.info("ONNX export verified -> %s", path)
        return path

    def to_tflite(
        self,
        path: str | Path,
        quantize: bool = False,
        onnx_path: Optional[str | Path] = None,
        quantize_type: Literal["int8", "float16"] = "int8",
        calibration_data: Any = None,
        int8_io: bool = True,
        tflite_backend: Literal["auto", "direct", "tensorflow"] = "auto",
    ) -> Path:
        """
        Export model to TFLite via ONNX (no temp folders left behind).

        Args:
            path: Output .tflite file path.
            quantize: Apply quantization.
            onnx_path: Where to keep the intermediate .onnx file
                (default: next to ``path``).
            quantize_type: "int8" or "float16".
            calibration_data: Representative inputs for full-int8 (Tensor,
                ndarray, DataLoader or iterable of batches).
                Without it, int8 means dynamic-range only.
            int8_io: With full-int8, also make input/output int8.
            tflite_backend: "auto", "direct" or "tensorflow".

        Returns:
            Path to the exported .tflite file. Details (quantization really
            applied, layout, scales, error vs PyTorch) are in ``last_result``.
        """
        if quantize_type not in {"int8", "float16"}:
            raise ValueError("quantize_type must be 'int8' or 'float16'")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _onnx_path = Path(onnx_path) if onnx_path else path.with_suffix(".onnx")
        # TFLite wants a static batch: export ONNX without dynamic axes.
        self.to_onnx(_onnx_path, dynamic_batch=False)

        calibration = None
        if calibration_data is not None:
            calibration = calibration_array(calibration_data, self.input_shape)

        if not quantize:
            quantization = "float32"
        elif quantize_type == "float16":
            quantization = "float16"
        elif calibration is not None:
            quantization = "full_integer"
        else:
            warnings.warn(
                "to_tflite(quantize=True) without calibration_data gives "
                "dynamic-range quantization (int8 weights, float32 activations "
                "and I/O), NOT full int8. Pass calibration_data= for full int8.",
                UserWarning,
                stacklevel=2,
            )
            quantization = "dynamic_range"

        self.last_result = convert_onnx_to_tflite(
            _onnx_path,
            path,
            quantization=quantization,  # type: ignore[arg-type]
            calibration=calibration,
            int8_io=int8_io,
            backend=tflite_backend,
            reference_fn=_reference_fn(self.model),
            input_shape=self.input_shape,
        )
        size_kb = path.stat().st_size / 1024
        logger.info(
            "TFLite export -> %s (%.1f KB, %s)", path, size_kb, quantization
        )
        return path
