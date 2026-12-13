"""Model size, compute, memory and (rough) latency estimates for edge devices."""

from __future__ import annotations

import math
from typing import Any, Dict, Literal

import torch
import torch.nn as nn

from torchloop._model_state import export_mode
from torchloop.edge.firmware import DEVICE_PROFILES

# Very rough milliseconds per MFLOP. Real latency depends on kernels, memory
# and clock; measure on the device before relying on these.
LATENCY_PER_MFLOP = {
    "esp32": 0.5,
    "esp32s3": 0.25,
    "rp2040": 1.5,
    "stm32f4": 0.8,
    "stm32h7": 0.2,
    "nrf52840": 1.0,
    "rpi": 0.05,
    "jetson": 0.01,
    "desktop": 0.001,
}

BYTES_PER_ELEMENT = {"float32": 4, "float16": 2, "int8": 1}

_MB = 1024 * 1024


def estimate_model(
    model: torch.nn.Module,
    input_shape: tuple[int, ...],
    target_device: str = "desktop",
    dtype: Literal["float32", "float16", "int8"] = "float32",
) -> Dict[str, Any]:
    """Estimate parameters, compute, memory and latency for a target device.

    Args:
        model: PyTorch model to inspect. It is left unchanged (training flag
            restored, hooks always removed).
        input_shape: Input tensor shape, including the batch dimension.
        target_device: ``desktop``, ``rpi``, ``jetson`` or a microcontroller:
            ``esp32``, ``esp32s3``, ``rp2040``, ``stm32f4``, ``stm32h7``,
            ``nrf52840``.
        dtype: Deployed precision: ``float32`` (4 bytes), ``float16`` (2) or
            ``int8`` (1). Sizes and memory use this.

    Returns:
        ``params``, ``param_size_mb``, ``macs``, ``flops``,
        ``peak_activation_bytes`` (largest input+output pair of any layer
        alive at once), ``estimated_ram_mb``, ``estimated_latency_ms`` (a rough
        estimate, flagged by ``latency_is_estimate``), and for
        microcontrollers ``flash_bytes``, ``ram_bytes``, ``fits_flash`` and
        ``fits_ram``. On microcontrollers weights live in flash, so RAM is the
        activations only.

    Raises:
        ValueError: If inputs are invalid.
    """
    if len(input_shape) < 2:
        raise ValueError("input_shape must contain at least batch and feature dims")
    if target_device not in LATENCY_PER_MFLOP:
        raise ValueError(
            "target_device must be one of " + ", ".join(LATENCY_PER_MFLOP)
        )
    if dtype not in BYTES_PER_ELEMENT:
        raise ValueError("dtype must be 'float32', 'float16' or 'int8'")
    bpe = BYTES_PER_ELEMENT[dtype]

    params = int(sum(p.numel() for p in model.parameters()))
    param_bytes = params * bpe
    stats = _profile(model, input_shape, bpe)
    flops = stats["flops"]
    latency = flops / 1_000_000.0 * LATENCY_PER_MFLOP[target_device]

    is_mcu = target_device in DEVICE_PROFILES
    ram_bytes = stats["peak_activation_bytes"] + (0 if is_mcu else param_bytes)

    result: Dict[str, Any] = {
        "params": params,
        "param_size_mb": round(param_bytes / _MB, 4),
        "dtype": dtype,
        "macs": int(stats["macs"]),
        "flops": int(flops),
        "peak_activation_bytes": int(stats["peak_activation_bytes"]),
        "estimated_ram_mb": round(ram_bytes / _MB, 4),
        "estimated_latency_ms": round(latency, 4),
        "latency_is_estimate": True,
    }
    if is_mcu:
        profile = DEVICE_PROFILES[target_device]
        result.update(
            flash_bytes=param_bytes,
            ram_bytes=ram_bytes,
            fits_flash=param_bytes <= profile["flash_kb"] * 1024,
            fits_ram=ram_bytes <= (profile["sram_kb"] + profile["psram_kb"]) * 1024,
        )
    else:
        result.update(fits_flash=None, fits_ram=None)
    return result


def _numel(x: Any) -> int:
    if isinstance(x, torch.Tensor):
        return x.numel()
    if isinstance(x, (tuple, list)):
        return sum(_numel(t) for t in x)
    if isinstance(x, dict):
        return sum(_numel(t) for t in x.values())
    return 0


def _first_tensor(x: Any) -> torch.Tensor | None:
    if isinstance(x, torch.Tensor):
        return x
    if isinstance(x, (tuple, list)):
        for item in x:
            t = _first_tensor(item)
            if t is not None:
                return t
    return None


def _conv_macs(
    module: nn.modules.conv._ConvNd, inp: torch.Tensor, out: torch.Tensor
) -> int:
    kernel = int(math.prod(module.kernel_size))
    groups = int(module.groups)
    if isinstance(module, nn.modules.conv._ConvTransposeNd):
        per_input = (int(module.out_channels) // groups) * kernel
        return inp.numel() * per_input
    per_output = (int(module.in_channels) // groups) * kernel
    return out.numel() * per_output


def _rnn_macs(module: nn.RNNBase, inp: torch.Tensor) -> int:
    gates = {"LSTM": 4, "GRU": 3}.get(module.mode, 1)
    if inp.dim() == 2:  # unbatched (T, F)
        steps, batch = inp.shape[0], 1
    elif module.batch_first:
        batch, steps = inp.shape[0], inp.shape[1]
    else:
        steps, batch = inp.shape[0], inp.shape[1]
    hidden = module.hidden_size
    directions = 2 if module.bidirectional else 1
    macs = 0
    in_size = module.input_size
    for _layer in range(module.num_layers):
        macs += directions * gates * (in_size * hidden + hidden * hidden)
        in_size = hidden * directions
    return macs * steps * batch


def _mha_macs(module: nn.MultiheadAttention, args: tuple, kwargs: dict) -> int:
    query = args[0] if args else kwargs["query"]
    key = args[1] if len(args) > 1 else kwargs.get("key", query)
    embed = module.embed_dim
    if query.dim() == 2:  # unbatched (L, E)
        batch, q_len, k_len = 1, query.shape[0], key.shape[0]
    elif module.batch_first:
        batch, q_len, k_len = query.shape[0], query.shape[1], key.shape[1]
    else:
        batch, q_len, k_len = query.shape[1], query.shape[0], key.shape[0]
    projections = q_len * embed * embed + k_len * module.kdim * embed
    projections += k_len * module.vdim * embed + q_len * embed * embed
    attention = 2 * q_len * k_len * embed  # scores and weighted sum
    return batch * (projections + attention)


_POOLS = (
    nn.modules.pooling._MaxPoolNd,
    nn.modules.pooling._AvgPoolNd,
    nn.modules.pooling._AdaptiveAvgPoolNd,
    nn.modules.pooling._AdaptiveMaxPoolNd,
)
_NORMS = (nn.modules.batchnorm._BatchNorm, nn.LayerNorm, nn.GroupNorm)


def _profile(
    model: torch.nn.Module,
    input_shape: tuple[int, ...],
    bytes_per_element: int,
) -> Dict[str, int]:
    """Run one forward pass with hooks; count MACs/FLOPs and peak activations."""
    totals = {"macs": 0, "flops": 0, "peak_activation_bytes": 0}
    handles = []

    def account(module: nn.Module, args: tuple, kwargs: dict, out: Any) -> None:
        inp = _first_tensor(args) if args else _first_tensor(list(kwargs.values()))
        out_t = _first_tensor(out)
        macs = flops = 0
        if (
            isinstance(module, nn.modules.conv._ConvNd)
            and inp is not None
            and out_t is not None
        ):
            macs = _conv_macs(module, inp, out_t)
        elif isinstance(module, nn.Linear) and inp is not None:
            rows = inp.numel() // module.in_features
            macs = rows * module.in_features * module.out_features
        elif isinstance(module, nn.RNNBase) and inp is not None:
            macs = _rnn_macs(module, inp)
        elif isinstance(module, nn.MultiheadAttention):
            macs = _mha_macs(module, args, kwargs)
        elif isinstance(module, _NORMS) and out_t is not None:
            flops = 2 * out_t.numel()
        elif isinstance(module, _POOLS) and inp is not None:
            flops = inp.numel()
        totals["macs"] += int(macs)
        totals["flops"] += int(2 * macs + flops)

        if not any(True for _ in module.children()) or isinstance(
            module, (nn.MultiheadAttention, nn.RNNBase)
        ):
            live = (_numel(args) + _numel(kwargs) + _numel(out)) * bytes_per_element
            totals["peak_activation_bytes"] = max(totals["peak_activation_bytes"], live)

    for module in model.modules():
        if module is model and any(True for _ in model.children()):
            continue
        handles.append(module.register_forward_hook(account, with_kwargs=True))

    try:
        with export_mode(model) as device, torch.no_grad():
            model(torch.randn(*input_shape, device=device))
    finally:
        for handle in handles:
            handle.remove()
    return totals


def _estimate_flops(model: torch.nn.Module, input_shape: tuple[int, ...]) -> int:
    """FLOPs (2 x MACs plus norm/pool work) for one forward pass."""
    return _profile(model, input_shape, 4)["flops"]


def _get_model_device(model: torch.nn.Module) -> torch.device:
    """Return model device, defaulting to CPU for parameterless modules."""
    from torchloop._model_state import model_device

    return model_device(model)
