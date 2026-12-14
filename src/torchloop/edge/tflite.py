"""One ONNX -> TFLite pipeline shared by ``deploy_to_edge`` and ``Exporter``.

Two backends, picked automatically (``backend="auto"``):

* ``"direct"``: onnx2tf >= 2 (Python 3.12+) with
  ``tflite_backend="flatbuffer_direct"``. It writes the ``.tflite`` itself, so
  TensorFlow is not needed.
* ``"tensorflow"``: onnx2tf writes a SavedModel and ``tf.lite.TFLiteConverter``
  turns it into a ``.tflite``. Used with onnx2tf 1.x (Python 3.10/3.11) and as
  a fallback on 3.12+ when TensorFlow is installed
  (``pip install 'torchloop[tensorflow]'``).

Quantization modes (``quantization``):

* ``"float32"``: no quantization.
* ``"float16"``: float16 weights.
* ``"dynamic_range"``: int8 weights, float32 activations and I/O. TensorFlow
  Lite Micro cannot run this.
* ``"full_integer"``: int8 weights *and* activations, calibrated with real
  samples; int8 input/output when ``int8_io=True``. This is what
  microcontrollers (ESP32, STM32, Arduino) need.
"""
# pyright: reportMissingImports=false

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import io
import logging
import os
import shutil
import sys
import tempfile
import warnings
from collections.abc import Callable, Iterable, Iterator
from importlib import import_module
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np

logger = logging.getLogger("torchloop")

Quantization = Literal["float32", "float16", "dynamic_range", "full_integer"]
Backend = Literal["auto", "direct", "tensorflow"]

MCU_TARGETS = frozenset({"esp32", "rpi_pico", "rpi_pico2"})
MAX_CALIBRATION_SAMPLES = 200
VERIFY_SAMPLES = 8
RELATIVE_ERROR_LIMIT = 0.05

# onnx2tf 1.x downloads this file from GitHub for 3-channel inputs unless it
# already exists in the current working directory.
_ONNX2TF_SAMPLE_FILE = "calibration_image_sample_data_20x128x128x3_float32.npy"

_QUANT_SUFFIX = {
    "float32": "_float32.tflite",
    "float16": "_float16.tflite",
    "dynamic_range": "_dynamic_range_quant.tflite",
}

ReferenceFn = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Calibration data
# ---------------------------------------------------------------------------


def calibration_array(
    data: Any,
    input_shape: tuple[int, ...],
    max_samples: int = MAX_CALIBRATION_SAMPLES,
) -> np.ndarray:
    """Turn calibration data into a float32 array of shape ``(N, *input_shape[1:])``.

    Args:
        data: A torch Tensor, numpy array, DataLoader or any iterable of
            batches. For ``(inputs, targets)`` tuples or lists only the inputs
            are used. A single sample without a batch dimension is accepted.
        input_shape: The model input shape, including the batch dimension.
        max_samples: Stop after this many samples.

    Raises:
        ValueError: If the data is empty or a sample does not match
            ``input_shape[1:]``.
    """
    sample_shape = tuple(int(d) for d in input_shape[1:])
    chunks: list[np.ndarray] = []
    count = 0
    for batch in _iter_batches(data):
        arr = _to_numpy(batch).astype(np.float32, copy=False)
        if arr.shape == sample_shape:
            arr = arr[None]
        if tuple(arr.shape[1:]) != sample_shape:
            raise ValueError(
                f"calibration_data sample shape {tuple(arr.shape[1:])} does not "
                f"match input_shape[1:] {sample_shape}"
            )
        chunks.append(arr[: max_samples - count])
        count += len(chunks[-1])
        if count >= max_samples:
            break
    if count == 0:
        raise ValueError("calibration_data is empty")
    return np.ascontiguousarray(np.concatenate(chunks, axis=0))


def _iter_batches(data: Any) -> Iterator[Any]:
    if _is_array_like(data):
        yield data
        return
    if isinstance(data, Iterable):
        for item in data:
            if isinstance(item, (tuple, list)) and item and _is_array_like(item[0]):
                item = item[0]
            elif isinstance(item, dict):
                item = item.get("input", item.get("inputs", next(iter(item.values()))))
            yield item
        return
    raise TypeError(
        "calibration_data must be a Tensor, ndarray, DataLoader or iterable of "
        f"batches, not {type(data).__name__}"
    )


def _is_array_like(obj: Any) -> bool:
    return isinstance(obj, np.ndarray) or (
        hasattr(obj, "detach") and hasattr(obj, "shape")
    )


def _to_numpy(obj: Any) -> np.ndarray:
    if isinstance(obj, np.ndarray):
        return obj
    if hasattr(obj, "detach"):
        return obj.detach().cpu().numpy()
    return np.asarray(obj)


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------


def onnx2tf_major_version() -> Optional[int]:
    """Return onnx2tf's major version, or None if it is not installed.

    ``importlib.metadata`` is used because ``onnx2tf.convert`` is wrapped by a
    decorator and ``inspect.signature`` does not show its parameters.
    """
    try:
        version = importlib.metadata.version("onnx2tf")
    except importlib.metadata.PackageNotFoundError:
        return None
    try:
        return int(version.split(".")[0])
    except ValueError:
        return None


def tensorflow_available() -> bool:
    """Return True if TensorFlow can be imported (without importing it)."""
    try:
        return importlib.util.find_spec("tensorflow") is not None
    except (ImportError, ValueError):
        return False


def select_backend(
    backend: str = "auto",
    quantization: str = "full_integer",
) -> str:
    """Pick the TFLite backend that ``backend="auto"`` resolves to.

    Raises:
        ValueError: For an unknown backend name.
        RuntimeError: If the requested backend cannot run here.
    """
    if backend not in {"auto", "direct", "tensorflow"}:
        raise ValueError("tflite_backend must be 'auto', 'direct' or 'tensorflow'")
    major = onnx2tf_major_version()
    if major is None:
        raise RuntimeError(
            "onnx2tf is not installed. Reinstall torchloop: "
            "pip install --force-reinstall torchloop"
        )
    has_tf = tensorflow_available()
    if backend == "direct":
        if major < 2:
            raise RuntimeError(
                "The direct TFLite backend needs onnx2tf>=2 (Python 3.12+)."
            )
        return "direct"
    if backend == "tensorflow":
        if not has_tf:
            raise RuntimeError(_NO_TF_MESSAGE)
        return "tensorflow"
    # auto
    if major < 2:
        return "tensorflow"
    if quantization == "float16" and has_tf:
        # the direct float16 file is fp16 end to end; TF keeps float32 I/O
        return "tensorflow"
    return "direct"


_NO_TF_MESSAGE = (
    "This conversion needs the TensorFlow backend, but TensorFlow is not "
    "installed. Install it with: pip install 'torchloop[tensorflow]'"
)


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------


def convert_onnx_to_tflite(
    onnx_path: str | Path,
    output_path: str | Path,
    *,
    quantization: Quantization = "float32",
    calibration: Optional[np.ndarray] = None,
    int8_io: bool = True,
    backend: Backend = "auto",
    reference_fn: Optional[ReferenceFn] = None,
    input_shape: Optional[tuple[int, ...]] = None,
) -> dict[str, Any]:
    """Convert an ONNX file to ``.tflite`` and verify it against PyTorch.

    Args:
        onnx_path: ONNX model (single input).
        output_path: Where to write the ``.tflite`` file.
        quantization: ``float32``, ``float16``, ``dynamic_range`` or
            ``full_integer``.
        calibration: Float32 samples in PyTorch layout (``N, C, ...``), from
            :func:`calibration_array`. Required for ``full_integer``.
        int8_io: For ``full_integer``, make the model input and output int8.
        backend: ``auto``, ``direct`` or ``tensorflow``.
        reference_fn: Maps a PyTorch-layout batch to the PyTorch output, used to
            measure the conversion error.
        input_shape: Model input shape; used for random verification samples
            when ``calibration`` is None.

    Returns:
        What was really produced: quantization, backend, input layout, I/O
        dtypes, shapes, scales and zero points, and the measured error.
    """
    if quantization not in {"float32", "float16", "dynamic_range", "full_integer"}:
        raise ValueError(f"unknown quantization {quantization!r}")
    if quantization == "full_integer" and calibration is None:
        raise ValueError("full_integer quantization needs calibration data")

    # absolute: onnx2tf runs with its cwd set to a temp folder
    onnx_path = Path(onnx_path).resolve()
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    chosen = select_backend(backend, quantization)

    if chosen == "direct" and quantization == "float16":
        warnings.warn(
            "The direct (TensorFlow-free) backend's float16 model is float16 end "
            "to end: only GPU/NPU delegates can run it, not the CPU runtime. "
            "Install TensorFlow (pip install 'torchloop[tensorflow]') for a "
            "weights-only float16 model with float32 input/output.",
            UserWarning,
            stacklevel=3,
        )

    try:
        layout = _convert_with(
            chosen, onnx_path, output_path, quantization, calibration, int8_io
        )
    except Exception as exc:
        if chosen != "direct" or backend != "auto":
            raise
        if not tensorflow_available():
            raise RuntimeError(
                f"The TensorFlow-free TFLite converter failed ({_root_cause(exc)})."
                f"{_output_tail(exc)} "
                "Install the TensorFlow backend and retry: "
                "pip install 'torchloop[tensorflow]'"
            ) from exc
        warnings.warn(
            f"Direct TFLite conversion failed ({_root_cause(exc)}); retrying with the "
            "TensorFlow backend.",
            UserWarning,
            stacklevel=3,
        )
        chosen = "tensorflow"
        layout = _convert_with(
            chosen, onnx_path, output_path, quantization, calibration, int8_io
        )

    result = describe_tflite(output_path)
    result.update(
        quantization=quantization,
        quantized=quantization != "float32",
        tflite_backend=chosen,
        input_layout=layout,
    )

    if reference_fn is not None:
        samples = _verification_samples(calibration, input_shape)
        result.update(verify_tflite(output_path, samples, reference_fn, layout))
        rel = result["relative_error"]
        if rel > RELATIVE_ERROR_LIMIT:
            if chosen == "direct" and backend == "auto" and tensorflow_available():
                warnings.warn(
                    f"Direct TFLite conversion error is {rel:.1%} of the output "
                    "range; re-converting with the TensorFlow backend.",
                    UserWarning,
                    stacklevel=3,
                )
                layout = _convert_with(
                    "tensorflow", onnx_path, output_path, quantization,
                    calibration, int8_io,
                )
                result.update(describe_tflite(output_path))
                result.update(tflite_backend="tensorflow", input_layout=layout)
                result.update(
                    verify_tflite(output_path, samples, reference_fn, layout)
                )
                rel = result["relative_error"]
            if rel > RELATIVE_ERROR_LIMIT:
                hint = (
                    " Install TensorFlow for a more accurate converter: "
                    "pip install 'torchloop[tensorflow]'."
                    if result["tflite_backend"] == "direct"
                    else ""
                )
                warnings.warn(
                    f"The .tflite output differs from PyTorch by {rel:.1%} of the "
                    f"output range (max abs error {result['max_abs_error']:.4g})."
                    " Use more representative calibration_data, or check the "
                    f"accuracy on real data before deploying.{hint}",
                    UserWarning,
                    stacklevel=3,
                )
    return result


def _output_tail(exc: BaseException) -> str:
    """onnx2tf's last console lines, if the error came from it."""
    seen = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, Onnx2TfError) and current.output_tail:
            return f"\n--- onnx2tf output (last lines) ---\n{current.output_tail}\n"
        current = current.__cause__ or current.__context__
    return ""


def _root_cause(exc: BaseException) -> str:
    """The innermost exception message (onnx2tf wraps the useful one)."""
    seen = set()
    while id(exc) not in seen:
        seen.add(id(exc))
        nxt = exc.__cause__ or exc.__context__
        if nxt is None:
            break
        exc = nxt
    return f"{type(exc).__name__}: {exc}"


def _convert_with(
    backend: str,
    onnx_path: Path,
    output_path: Path,
    quantization: str,
    calibration: Optional[np.ndarray],
    int8_io: bool,
) -> str:
    """Run one backend; return the input layout of the produced model."""
    with (
        tempfile.TemporaryDirectory(prefix="torchloop_tflite_") as tmp,
        _quiet_native_output(),
    ):
        work = Path(tmp)
        if backend == "direct":
            return _convert_direct(
                onnx_path, output_path, work, quantization, calibration, int8_io
            )
        return _convert_tensorflow(
            onnx_path, output_path, work, quantization, calibration, int8_io
        )


def _convert_direct(
    onnx_path: Path,
    output_path: Path,
    work: Path,
    quantization: str,
    calibration: Optional[np.ndarray],
    int8_io: bool,
) -> str:
    """onnx2tf>=2 writes the .tflite itself (no TensorFlow)."""
    f32_dir = work / "float32"
    _run_onnx2tf(
        work,
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(f32_dir),
        tflite_backend="flatbuffer_direct",
        output_dynamic_range_quantized_tflite=quantization == "dynamic_range",
    )
    f32_file = _find_tflite(f32_dir, "_float32.tflite")
    onnx_shape = _onnx_input_shape(onnx_path)
    layout = _layout_for(onnx_shape, _tflite_input_shape(f32_file))

    if quantization != "full_integer":
        produced = _find_tflite(f32_dir, _QUANT_SUFFIX[quantization])
        shutil.copyfile(produced, output_path)
        return layout

    assert calibration is not None
    calib_file = work / "calibration.npy"
    np.save(calib_file, to_layout(calibration, layout))
    q_dir = work / "int8"
    kwargs: dict[str, Any] = {}
    if int8_io:
        # Only for int8 I/O: onnx2tf rejects input/output_quant_dtype="float32".
        # It always also writes *_integer_quant.tflite (int8 inside, float I/O).
        kwargs.update(input_quant_dtype="int8", output_quant_dtype="int8")
    _run_onnx2tf(
        work,
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(q_dir),
        tflite_backend="flatbuffer_direct",
        output_integer_quantized_tflite=True,
        custom_input_op_name_np_data_path=[
            [_onnx_input_name(onnx_path), str(calib_file), np.zeros(1), np.ones(1)]
        ],
        **kwargs,
    )
    suffix = "_full_integer_quant.tflite" if int8_io else "_integer_quant.tflite"
    shutil.copyfile(_find_tflite(q_dir, suffix), output_path)
    return layout


def _convert_tensorflow(
    onnx_path: Path,
    output_path: Path,
    work: Path,
    quantization: str,
    calibration: Optional[np.ndarray],
    int8_io: bool,
) -> str:
    """onnx2tf -> SavedModel -> tf.lite.TFLiteConverter."""
    try:
        tf = import_module("tensorflow")
    except ImportError as exc:
        raise RuntimeError(_NO_TF_MESSAGE) from exc

    saved_model = work / "saved_model"
    kwargs: dict[str, Any] = {}
    if (onnx2tf_major_version() or 1) >= 2:
        kwargs["tflite_backend"] = "tf_converter"
    _run_onnx2tf(
        work,
        input_onnx_file_path=str(onnx_path),
        output_folder_path=str(saved_model),
        **kwargs,
    )

    # A float32 pass first: cheap, and tells us the input layout.
    float_model = tf.lite.TFLiteConverter.from_saved_model(str(saved_model)).convert()
    float_file = work / "float32.tflite"
    float_file.write_bytes(float_model)
    layout = _layout_for(_onnx_input_shape(onnx_path), _tflite_input_shape(float_file))
    if quantization == "float32":
        output_path.write_bytes(float_model)
        return layout

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if quantization == "float16":
        converter.target_spec.supported_types = [tf.float16]
    elif quantization == "full_integer":
        assert calibration is not None
        samples = to_layout(calibration, layout)

        def representative_dataset() -> Iterator[list[np.ndarray]]:
            for sample in samples:
                yield [sample[None].astype(np.float32)]

        converter.representative_dataset = representative_dataset
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if int8_io:
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8
    output_path.write_bytes(converter.convert())
    return layout


def _run_onnx2tf(work: Path, **kwargs: Any) -> None:
    """Call onnx2tf.convert without side effects on the user's process.

    * cwd is a temp folder, so onnx2tf writes nothing into the user's folder;
    * the RGB sample file onnx2tf 1.x would download is pre-written there;
    * ``warnings.catch_warnings`` undoes the ``simplefilter("ignore")`` that
      onnx2tf runs on import, which would silence every warning in the process;
    * its console output (onnx2tf 2.x prints progress bars even with
      ``verbosity="error"``, ~90 KB per export) is captured, logged at DEBUG and
      the last lines are put into the error if the conversion fails.
    """
    sample = work / _ONNX2TF_SAMPLE_FILE
    if not sample.exists():
        rng = np.random.default_rng(0)
        np.save(sample, rng.random((20, 128, 128, 3), dtype=np.float32))
    kwargs.setdefault("non_verbose", True)
    kwargs.setdefault("verbosity", "error")
    log = io.StringIO()
    with (
        warnings.catch_warnings(),
        _chdir(work),
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        try:
            onnx2tf = import_module("onnx2tf")
            onnx2tf.convert(**kwargs)
        except Exception as exc:
            tail = "\n".join(log.getvalue().strip().splitlines()[-15:])
            raise Onnx2TfError(str(exc), tail) from exc
    logger.debug("onnx2tf output:\n%s", log.getvalue())


@contextlib.contextmanager
def _quiet_native_output() -> Iterator[None]:
    """Capture what C/C++ code writes to the process's stdout/stderr.

    TensorFlow's converter logs from C++ ("SavedModel load ... Took N
    microseconds") straight to file descriptors 1 and 2, past ``sys.stdout``.
    The text is logged at DEBUG instead. Does nothing if the descriptors are
    not available (e.g. a GUI process without a console).
    """
    saved: list[tuple[int, int]] = []
    sink = tempfile.TemporaryFile()
    try:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (AttributeError, ValueError):
                pass
        for fd in (1, 2):
            try:
                saved.append((fd, os.dup(fd)))
                os.dup2(sink.fileno(), fd)
            except OSError:
                pass
    except Exception:
        saved.clear()
    try:
        yield
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (AttributeError, ValueError):
                pass
        for fd, copy in saved:
            os.dup2(copy, fd)
            os.close(copy)
        sink.seek(0)
        text = sink.read().decode("utf-8", errors="replace").strip()
        sink.close()
        if text:
            logger.debug("native converter output:\n%s", text)


class Onnx2TfError(RuntimeError):
    """onnx2tf failed; ``output_tail`` holds the end of its console output."""

    def __init__(self, message: str, output_tail: str = "") -> None:
        self.output_tail = output_tail
        text = f"onnx2tf failed: {message}"
        if output_tail:
            text += f"\n--- onnx2tf output (last lines) ---\n{output_tail}"
        super().__init__(text)


@contextlib.contextmanager
def _chdir(path: Path) -> Iterator[None]:
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _find_tflite(folder: Path, suffix: str) -> Path:
    """The onnx2tf output ``<stem><suffix>``.

    A plain ``*_integer_quant.tflite`` glob also matches
    ``*_full_integer_quant.tflite``, which sorts first; all outputs share the
    same stem, so the shortest match is the exact one.
    """
    matches = list(folder.glob(f"*{suffix}"))
    if not matches:
        found = sorted(p.name for p in folder.glob("*.tflite"))
        raise RuntimeError(
            f"onnx2tf did not produce a '*{suffix}' file (found: {found})"
        )
    return min(matches, key=lambda p: (len(p.name), p.name))


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


_LAYOUTS = {
    (2, False): "NC",
    (3, False): "NCW",
    (3, True): "NWC",
    (4, False): "NCHW",
    (4, True): "NHWC",
    (5, False): "NCDHW",
    (5, True): "NDHWC",
}


def _layout_for(onnx_shape: tuple[int, ...], tflite_shape: tuple[int, ...]) -> str:
    """Name the layout onnx2tf gave the input (it moves channels last for rank>=3)."""
    rank = len(onnx_shape)
    channels_last = False
    if rank >= 3:
        moved = (onnx_shape[0], *onnx_shape[2:], onnx_shape[1])
        # onnx2tf moves channels last by default; only an exact NC... match
        # that differs from the moved shape means it kept channels first.
        channels_last = not (
            tuple(tflite_shape) == tuple(onnx_shape) and moved != tuple(onnx_shape)
        )
    fallback = "channels_last" if channels_last else "channels_first"
    return _LAYOUTS.get((rank, channels_last), fallback)


def is_channels_last(layout: str) -> bool:
    """True for NWC/NHWC/NDHWC layouts."""
    return (layout.endswith("C") and layout != "NC") or layout == "channels_last"


def to_layout(x: np.ndarray, layout: str) -> np.ndarray:
    """Move a PyTorch-layout (N, C, ...) array into the TFLite input layout."""
    if is_channels_last(layout) and x.ndim >= 3:
        return np.ascontiguousarray(np.moveaxis(x, 1, -1))
    return x


def _onnx_model(onnx_path: Path) -> Any:
    onnx = import_module("onnx")  # pyright: ignore[reportMissingImports]
    return onnx.load(str(onnx_path), load_external_data=False)


def _onnx_graph_inputs(onnx_path: Path) -> list[Any]:
    graph = _onnx_model(onnx_path).graph
    initializers = {init.name for init in graph.initializer}
    return [i for i in graph.input if i.name not in initializers]


def _onnx_input_name(onnx_path: Path) -> str:
    return _onnx_graph_inputs(onnx_path)[0].name


def _onnx_input_shape(onnx_path: Path) -> tuple[int, ...]:
    dims = _onnx_graph_inputs(onnx_path)[0].type.tensor_type.shape.dim
    return tuple(int(d.dim_value) if d.dim_value > 0 else 1 for d in dims)


# ---------------------------------------------------------------------------
# Inspecting and verifying a .tflite file
# ---------------------------------------------------------------------------


def load_interpreter(path: str | Path, no_default_delegates: bool = False) -> Any:
    """Create a TFLite interpreter (LiteRT, falling back to tflite-runtime / TF)."""
    try:
        mod = import_module("ai_edge_litert.interpreter")
    except ImportError:
        try:
            mod = import_module("tflite_runtime.interpreter")
        except ImportError:
            mod = import_module("tensorflow").lite
    kwargs: dict[str, Any] = {"model_path": str(path)}
    if no_default_delegates and hasattr(mod, "OpResolverType"):
        kwargs["experimental_op_resolver_type"] = (
            mod.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES
        )
    interpreter = mod.Interpreter(**kwargs)
    interpreter.allocate_tensors()
    return interpreter


def describe_tflite(path: str | Path) -> dict[str, Any]:
    """Input/output dtype, shape, scale and zero point of a .tflite model.

    Firmware needs the scale and zero point to quantize sensor input
    (``q = x / scale + zero_point``) and dequantize the output.
    """
    interp = load_interpreter(path)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    in_scale, in_zp = inp["quantization"]
    out_scale, out_zp = out["quantization"]
    return {
        "input_dtype": np.dtype(inp["dtype"]).name,
        "output_dtype": np.dtype(out["dtype"]).name,
        "input_shape": [int(d) for d in inp["shape"]],
        "output_shape": [int(d) for d in out["shape"]],
        "input_scale": float(in_scale),
        "input_zero_point": int(in_zp),
        "output_scale": float(out_scale),
        "output_zero_point": int(out_zp),
    }


def _tflite_input_shape(path: Path) -> tuple[int, ...]:
    return tuple(describe_tflite(path)["input_shape"])


def _verification_samples(
    calibration: Optional[np.ndarray],
    input_shape: Optional[tuple[int, ...]],
) -> np.ndarray:
    if calibration is not None:
        return calibration[:VERIFY_SAMPLES]
    if input_shape is None:
        raise ValueError("input_shape is needed to verify without calibration data")
    rng = np.random.default_rng(0)
    return rng.standard_normal(
        (VERIFY_SAMPLES, *input_shape[1:]), dtype=np.float32
    )


def run_tflite(interp: Any, batch: np.ndarray, layout: str) -> np.ndarray:
    """Run a PyTorch-layout float batch through a TFLite interpreter.

    Handles the layout transpose and int8/uint8 quantize/dequantize. Returns
    the float output.
    """
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    x = to_layout(batch.astype(np.float32), layout)
    dtype = np.dtype(inp["dtype"])
    if dtype.kind in "iu":
        scale, zp = inp["quantization"]
        info = np.iinfo(dtype)
        x = np.clip(np.round(x / scale + zp), info.min, info.max).astype(dtype)
    else:
        x = x.astype(dtype)
    interp.set_tensor(inp["index"], x)
    interp.invoke()
    y = interp.get_tensor(out["index"])
    if np.dtype(out["dtype"]).kind in "iu":
        scale, zp = out["quantization"]
        y = (y.astype(np.float32) - zp) * scale
    return y.astype(np.float32)


def verify_tflite(
    tflite_path: str | Path,
    samples: np.ndarray,
    reference_fn: ReferenceFn,
    layout: str,
) -> dict[str, float]:
    """Compare a .tflite model against PyTorch on ``samples``.

    Returns ``max_abs_error`` and ``relative_error`` (max abs error as a share
    of the PyTorch output range, see :func:`relative_error`).
    """
    interp = load_interpreter(tflite_path)
    batch = int(interp.get_input_details()[0]["shape"][0]) or 1
    max_err = 0.0
    references: list[np.ndarray] = []
    for start in range(0, len(samples), batch):
        chunk = samples[start:start + batch]
        if len(chunk) < batch:  # pad a static batch by repeating samples
            reps = -(-batch // len(chunk))
            chunk = np.concatenate([chunk] * reps)[:batch]
        got = run_tflite(interp, chunk, layout)
        want = np.asarray(reference_fn(chunk), dtype=np.float32)
        if got.shape != want.shape and want.ndim >= 3:
            moved = np.moveaxis(want, 1, -1)
            if moved.shape == got.shape:  # onnx2tf kept a channels-last output
                want = moved
        if got.shape != want.shape and got.size == want.size:
            got = got.reshape(want.shape)
        max_err = max(max_err, float(np.max(np.abs(got - want))))
        references.append(want)
    return {
        "max_abs_error": max_err,
        "relative_error": relative_error(max_err, np.concatenate(
            [r.reshape(-1) for r in references]
        )),
    }


def relative_error(max_abs_error: float, reference: np.ndarray) -> float:
    """Max abs error as a share of the PyTorch output range (max - min).

    The range stays meaningful when outputs are all near zero, where dividing
    by the largest absolute output overstates the error. If every output has
    the same value (range 0), the largest absolute output is used instead.
    """
    ref = np.asarray(reference, dtype=np.float64)
    if ref.size == 0:
        return 0.0
    spread = float(ref.max() - ref.min())
    if spread <= 1e-12:
        spread = float(np.max(np.abs(ref)))
    return max_abs_error / max(spread, 1e-12)


def tensor_dtypes(tflite_path: str | Path) -> dict[str, int]:
    """Count tensors per dtype in a .tflite model (no default delegates)."""
    interp = load_interpreter(tflite_path, no_default_delegates=True)
    counts: dict[str, int] = {}
    for detail in interp.get_tensor_details():
        name = np.dtype(detail["dtype"]).name
        counts[name] = counts.get(name, 0) + 1
    return counts


__all__ = [
    "MCU_TARGETS",
    "calibration_array",
    "convert_onnx_to_tflite",
    "describe_tflite",
    "load_interpreter",
    "onnx2tf_major_version",
    "run_tflite",
    "select_backend",
    "tensor_dtypes",
    "tensorflow_available",
    "to_layout",
    "verify_tflite",
]
