"""Raspberry Pi support: Pi 5/4/3/Zero 2 W, Pico / Pico 2, and Pi 5 + Hailo AI HAT.

Rules come from real tests (see the torchloop review report):
* 64-bit Raspberry Pi OS: LiteRT (ai-edge-litert) and ONNX Runtime ship ARM64 wheels;
  float32, dynamic-range and full-int8 .tflite all run correctly.
* 32-bit Raspberry Pi OS: only tflite-runtime 2.14 (Python <= 3.11) exists. float32 and
  full-int8 work; dynamic-range models give wrong results or fail to load, so they are
  never produced for 32-bit. ONNX Runtime has no 32-bit ARM wheels.
* Pico / Pico 2: TensorFlow Lite Micro needs full int8 (int8 input/output too).
* Hailo AI HAT/Kit: ONNX + calibration set, compiled to .hef with Hailo's Dataflow
  Compiler on an x86_64 Linux PC (not on the Pi).
"""

from __future__ import annotations

import math
import shutil
import warnings
from importlib import resources
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np

from torchloop.edge import firmware

LINUX_BOARDS: Dict[str, Dict[str, Any]] = {
    "rpi5": {"name": "Raspberry Pi 5", "cpu": "Cortex-A76", "min_ram_mb": 1024},
    "rpi4": {"name": "Raspberry Pi 4", "cpu": "Cortex-A72", "min_ram_mb": 1024},
    "rpi3": {"name": "Raspberry Pi 3", "cpu": "Cortex-A53", "min_ram_mb": 1024},
    "rpi_zero2w": {
        "name": "Raspberry Pi Zero 2 W",
        "cpu": "Cortex-A53",
        "min_ram_mb": 512,
    },
}
LINUX_BOARDS["rpi"] = {
    **LINUX_BOARDS["rpi4"],
    "name": "Raspberry Pi (generic, 4-class)",
}

PICO_BOARDS: Dict[str, Dict[str, Any]] = {
    "rpi_pico": {
        "name": "Raspberry Pi Pico (RP2040)",
        "pico_board": "pico",
        "sram_bytes": 264 * 1024,
        "flash_bytes": 2 * 1024 * 1024,
    },
    "rpi_pico2": {
        "name": "Raspberry Pi Pico 2 (RP2350)",
        "pico_board": "pico2",
        "sram_bytes": 520 * 1024,
        "flash_bytes": 4 * 1024 * 1024,
    },
}
# Firmware cost on top of the model and arena, measured by building the generated
# project in CI (pico-sdk 2.x + pico-tflmicro, CMSIS-NN) for a small CNN: about
# 145 KB of code and 10 KB of static RAM on both RP2040 and RP2350. Rounded up for
# stack and more kernels. The pico-firmware CI job fails if a real build ever
# needs more than torchloop predicts.
PICO_FIRMWARE_OVERHEAD = {
    "rpi_pico": {"flash": 160 * 1024, "ram": 12 * 1024},
    "rpi_pico2": {"flash": 160 * 1024, "ram": 16 * 1024},
}

HAILO_ARCHS = {
    "hailo8l": "AI HAT+ 13 TOPS / AI Kit (Hailo-8L, Dataflow Compiler 3.x)",
    "hailo8": "AI HAT+ 26 TOPS (Hailo-8, Dataflow Compiler 3.x)",
    "hailo10h": "AI HAT+ 2 (Hailo-10H, Dataflow Compiler 5.x)",
}

RPI_TARGETS = set(LINUX_BOARDS) | set(PICO_BOARDS) | {"rpi5_hailo"}


def kind(target: str) -> Optional[str]:
    if target in LINUX_BOARDS:
        return "linux"
    if target in PICO_BOARDS:
        return "pico"
    if target == "rpi5_hailo":
        return "hailo"
    return None


# ----------------------------------------------------------------------
# Pi 5 / 4 / 3 / Zero 2 W (Linux)
# ----------------------------------------------------------------------


def check_linux_options(
    target: str,
    os_bits: int,
    runtime: str,
    quantize: bool,
    quantize_type: str,
    has_calibration: bool,
) -> bool:
    """Validate options for a Linux Pi. Returns the (possibly changed) quantize flag."""
    if os_bits not in (32, 64):
        raise ValueError("os_bits must be 64 or 32")
    if runtime not in ("litert", "onnxruntime"):
        raise ValueError("runtime must be 'litert' or 'onnxruntime'")
    if os_bits == 32 and runtime == "onnxruntime":
        raise ValueError(
            "ONNX Runtime has no 32-bit ARM wheels. Use runtime='litert' "
            "(tflite-runtime 2.14) or install the 64-bit Raspberry Pi OS "
            "(Pi 3, Pi 4, Pi 5 and Zero 2 W all support it)."
        )
    if os_bits == 32 and quantize and quantize_type == "int8" and not has_calibration:
        warnings.warn(
            "32-bit Raspberry Pi OS uses tflite-runtime 2.14, which gives wrong results "
            "(or fails to load) for dynamic-range models. Exporting float32 instead; "
            "pass calibration_data for a full-int8 model.",
            UserWarning,
            stacklevel=3,
        )
        return False
    return quantize


def linux_card_fields(
    target: str,
    artifact: Path,
    input_shape: tuple[int, ...],
    info: Dict[str, Any],
    os_bits: int,
) -> Dict[str, Any]:
    """Extra model-card fields that run_on_pi.py and the Pi side need."""
    is_onnx = artifact.suffix == ".onnx"
    return {
        "board": LINUX_BOARDS[target]["name"],
        "os_bits": os_bits,
        "runtime": "onnxruntime"
        if is_onnx
        else ("litert" if os_bits == 64 else "tflite-runtime"),
        "torch_input_shape": list(input_shape),
        "input_layout": "NCHW" if is_onnx else info.get("input_layout", "NCHW"),
    }


def write_linux_bundle(
    target: str,
    artifact: Path,
    card_path: Path,
    os_bits: int,
) -> Dict[str, Any]:
    """run_on_pi.py, requirements and README next to the artifact and model card."""
    board = LINUX_BOARDS[target]
    folder = artifact.parent
    is_onnx = artifact.suffix == ".onnx"
    script = folder / "run_on_pi.py"
    _write(script, _template("run_on_pi.py"))
    script.chmod(0o755)
    req = folder / "requirements-pi.txt"
    _write(req, _pi_requirements(is_onnx, os_bits))
    readme = folder / "README-pi.md"
    _write(readme, _pi_readme(board["name"], artifact.name, is_onnx, os_bits))

    size_mb = artifact.stat().st_size / 2**20
    if size_mb * 4 > board["min_ram_mb"] * 0.5:
        warnings.warn(
            f"{artifact.name} is {size_mb:.1f} MB; it may not fit comfortably in the "
            f"{board['min_ram_mb']} MB of RAM on the smallest {board['name']}. "
            "Consider int8 (pass calibration_data).",
            UserWarning,
            stacklevel=3,
        )
    return {
        "board": board["name"],
        "model_card_path": str(card_path),
        "bundle_files": [str(p) for p in (artifact, card_path, script, req, readme)],
    }


def _pi_requirements(is_onnx: bool, os_bits: int) -> str:
    if is_onnx:
        return "# 64-bit Raspberry Pi OS\nnumpy\nonnxruntime\n"
    if os_bits == 32:
        return (
            "# 32-bit Raspberry Pi OS, Python <= 3.11 (Bookworm). Trixie's Python 3.13 has\n"
            "# no 32-bit TFLite runtime; use the 64-bit OS instead.\n"
            "numpy<2\ntflite-runtime==2.14.0\n"
        )
    return "# 64-bit Raspberry Pi OS\nnumpy\nai-edge-litert\n"


def _pi_readme(board: str, model: str, is_onnx: bool, os_bits: int) -> str:
    return f"""# Run {model} on a {board}

Copy this folder to the Pi (for example `scp -r . pi@raspberrypi.local:~/model`), then:

```bash
cd ~/model
python3 -m venv .venv && source .venv/bin/activate   # Raspberry Pi OS needs a venv for pip
pip install -r requirements-pi.txt
python3 run_on_pi.py                  # random input
python3 run_on_pi.py --input x.npy    # your input, PyTorch layout (N, C, H, W)
python3 run_on_pi.py --bench 100      # latency
```

* Built for {os_bits}-bit Raspberry Pi OS ({"ONNX Runtime" if is_onnx else "LiteRT / TFLite"}).
  Check with `getconf LONG_BIT`.
* `run_on_pi.py` reads `{Path(model).with_suffix(".json").name}` for the input layout and
  int8 scales, so you always pass inputs exactly as you did in PyTorch.
* Use the same preprocessing (resize, normalisation) as in training.
"""


# ----------------------------------------------------------------------
# Pico / Pico 2 (TensorFlow Lite Micro)
# ----------------------------------------------------------------------


def write_pico_project(
    target: str,
    artifact: Path,
    input_shape: tuple[int, ...],
    info: Dict[str, Any],
) -> Dict[str, Any]:
    """C header, main.cpp, CMakeLists.txt and README for a Pico SDK build."""
    board = PICO_BOARDS[target]
    ops = firmware.model_ops(artifact)
    missing = firmware.unsupported_tflm_ops(ops)
    if missing:
        raise ValueError(
            f"These layers have no TensorFlow Lite Micro kernel: {missing}. "
            "Replace them in the PyTorch model (see torchloop.edge.firmware.TFLM_RESOLVER "
            "for what is supported)."
        )

    arena, arena_source = firmware.tflm_arena(artifact)
    measured = arena if arena_source == "tflite-micro" else None
    arena_with_headroom = int(math.ceil(arena * 1.1 / 1024) * 1024)

    stem = artifact.stem
    project = artifact.parent / f"{stem}_{target}"
    project.mkdir(exist_ok=True)
    header_name = f"{stem}_model_data.h"
    io = {k: info[k] for k in _IO_KEYS if k in info}
    firmware.write_c_header(
        artifact,
        project / header_name,
        var_name="g_model",
        comment={
            "torch input shape": list(input_shape),
            "input layout": info.get("input_layout", "NCHW"),
            "input scale / zero point": (
                io.get("input_scale"),
                io.get("input_zero_point"),
            ),
            "output scale / zero point": (
                io.get("output_scale"),
                io.get("output_zero_point"),
            ),
        },
    )
    target_name = f"{stem}_{target}".replace("-", "_")
    fill = {
        "BOARD_NAME": board["name"],
        "MODEL_NAME": artifact.name,
        "HEADER_NAME": header_name,
        "VAR_NAME": "g_model",
        "ARENA_BYTES": str(arena_with_headroom),
        "ARENA_NOTE": (
            f" ({arena} B measured by tflite-micro, +10%)"
            if measured is not None
            else f" (~{arena} B estimated; pip install --pre tflite-micro to measure)"
        ),
        "INPUT_SCALE": repr(float(io.get("input_scale", 1.0))),
        "INPUT_ZERO_POINT": str(int(io.get("input_zero_point", 0))),
        "OUTPUT_SCALE": repr(float(io.get("output_scale", 1.0))),
        "OUTPUT_ZERO_POINT": str(int(io.get("output_zero_point", 0))),
        "INPUT_LAYOUT": info.get("input_layout", "NCHW"),
        "INPUT_COUNT": str(int(np.prod(input_shape[1:]))),
        "OP_COUNT": str(len(ops)),
        "RESOLVER_LINES": "\n".join(firmware.resolver_lines(ops)),
        "PICO_BOARD": board["pico_board"],
        "TARGET": target_name,
    }
    _write(project / "main.cpp", _fill(_template("pico_main.cpp"), fill))
    _write(project / "CMakeLists.txt", _fill(_template("pico_CMakeLists.txt"), fill))
    _write(project / "README-pico.md", _pico_readme(board, target_name, fill))

    overhead = PICO_FIRMWARE_OVERHEAD[target]
    flash_needed = artifact.stat().st_size + overhead["flash"]
    ram_needed = arena_with_headroom + overhead["ram"]
    fits_flash = flash_needed <= board["flash_bytes"]
    fits_ram = ram_needed <= board["sram_bytes"]
    if not (fits_flash and fits_ram):
        warnings.warn(
            f"Model may not fit on {board['name']}: needs ~{flash_needed // 1024} KB flash "
            f"(has {board['flash_bytes'] // 1024}) and ~{ram_needed // 1024} KB RAM "
            f"(has {board['sram_bytes'] // 1024}). Shrink the model or use the Pico 2.",
            UserWarning,
            stacklevel=3,
        )
    return {
        "board": board["name"],
        "firmware_dir": str(project),
        "header_path": str(project / header_name),
        "tflm_ops": ops,
        "tensor_arena_bytes": arena_with_headroom,
        "arena_bytes": arena_with_headroom,
        "arena_source": arena_source,
        "flash_needed_bytes": flash_needed,
        "ram_needed_bytes": ram_needed,
        "fits_flash": fits_flash,
        "fits_ram": fits_ram,
    }


def _pico_readme(board: Dict[str, Any], target: str, fill: Dict[str, str]) -> str:
    return f"""# {board["name"]} firmware for {fill["MODEL_NAME"]}

Generated by torchloop. Uses TensorFlow Lite Micro from
[pico-tflmicro](https://github.com/raspberrypi/pico-tflmicro).

```bash
sudo apt install cmake gcc-arm-none-eabi libnewlib-arm-none-eabi libstdc++-arm-none-eabi-newlib
git clone https://github.com/raspberrypi/pico-sdk && git -C pico-sdk submodule update --init lib/tinyusb
git clone https://github.com/raspberrypi/pico-tflmicro
export PICO_SDK_PATH=$PWD/pico-sdk PICO_TFLMICRO_PATH=$PWD/pico-tflmicro
cmake -B build -DPICO_BOARD={fill["PICO_BOARD"]} && cmake --build build -j
```

Flash: hold BOOTSEL, plug in USB, copy `build/{target}.uf2` to the drive that appears.
Open the serial port (115200 baud) to see `argmax=... latency=... us`.

* Edit `read_input()` in `main.cpp` to feed real sensor data, in the same units and
  normalisation as training and in **{fill["INPUT_LAYOUT"]}** order.
* Tensor arena: {fill["ARENA_BYTES"]} bytes{fill["ARENA_NOTE"]}.
* Pico W / Pico 2 W: pass `-DPICO_BOARD=pico_w` or `pico2_w`.
"""


# ----------------------------------------------------------------------
# Pi 5 + Hailo AI HAT+ / AI Kit
# ----------------------------------------------------------------------


def check_hailo_options(
    input_shape: tuple[int, ...], hailo_arch: str, dynamic_axes: Any
) -> None:
    if hailo_arch not in HAILO_ARCHS:
        raise ValueError(f"hailo_arch must be one of {sorted(HAILO_ARCHS)}")
    if len(input_shape) != 4:
        raise ValueError("Hailo targets need an image-style 4D input (N, C, H, W)")
    if dynamic_axes:
        raise ValueError("Hailo needs static shapes: remove dynamic_axes")


def write_hailo_bundle(
    onnx_path: Path,
    hailo_arch: str,
    calibration: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Calibration set + compile script for Hailo's Dataflow Compiler (x86_64 Linux)."""
    folder = onnx_path.parent
    stem = onnx_path.stem
    calib_path: Optional[Path] = None
    if calibration is not None:
        calib_path = folder / f"{stem}_calib_set.npy"
        # The Dataflow Compiler expects channels-last (N, H, W, C) float32 images.
        np.save(calib_path, np.ascontiguousarray(np.moveaxis(calibration, 1, -1)))
    else:
        warnings.warn(
            "No calibration_data: the Hailo script will use a random calibration set, "
            "which usually hurts accuracy badly. Pass 64-1024 real images.",
            UserWarning,
            stacklevel=3,
        )
    calib_arg = (
        f'--calib-set-path "{calib_path.name}"'
        if calib_path
        else "--use-random-calib-set"
    )
    dfc = "5.x" if hailo_arch == "hailo10h" else "3.x"
    script = folder / f"compile_{stem}_{hailo_arch}.sh"
    _write(
        script,
        f"""#!/usr/bin/env bash
# Generated by torchloop. Compile {onnx_path.name} for {HAILO_ARCHS[hailo_arch]}.
# Run on an x86_64 Linux PC with Hailo's Dataflow Compiler {dfc} installed
# (download from the Hailo Developer Zone). It does NOT run on the Raspberry Pi.
set -euo pipefail
cd "$(dirname "$0")"
hailo parser onnx "{onnx_path.name}" --net-name "{stem}" --hw-arch {hailo_arch} --har-path "{stem}.har"
hailo optimize "{stem}.har" --hw-arch {hailo_arch} {calib_arg} \\
  --output-har-path "{stem}_optimized.har"
hailo compiler "{stem}_optimized.har" --hw-arch {hailo_arch} --output-dir .
echo "Done: copy {stem}*.hef to the Pi 5 and run:  hailortcli run {stem}.hef"
"""
    )
    script.chmod(0o755)
    readme = folder / "README-hailo.md"
    _write(
        readme,
        f"""# {onnx_path.name} on a Raspberry Pi 5 + {HAILO_ARCHS[hailo_arch]}

1. On an **x86_64 Linux PC** with the Hailo Dataflow Compiler {dfc}:
   `bash {script.name}` -> produces `{stem}.hef`.
2. On the **Pi 5** (`sudo apt install hailo-all`, then reboot):
   `hailortcli run {stem}.hef` to check it loads and to measure FPS.

* Input is channels-last (N, H, W, C) on the Hailo side; the calibration set
  `{calib_path.name if calib_path else "(none)"}` is already in that layout.
* Put normalisation (mean/std) in the model or a Hailo model script (`.alls`) so
  the HEF sees the same values as PyTorch did.
* If `hailo parser` stops with "Parsing failed with recommendations for end node names",
  add `--end-node-names <the names it lists>` to the parser line and run again
  (open the ONNX in Netron to see node names).
* torchloop cannot run the Hailo compiler itself; this step is not verified by torchloop.
"""
    )
    files = [onnx_path, script, readme] + ([calib_path] if calib_path else [])
    return {
        "hailo_arch": hailo_arch,
        "hailo_compile_script": str(script),
        "bundle_files": [str(p) for p in files],
    }


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------

_IO_KEYS = (
    "input_dtype",
    "input_shape",
    "input_scale",
    "input_zero_point",
    "output_dtype",
    "output_scale",
    "output_zero_point",
)


def _template(name: str) -> str:
    return (
        resources.files("torchloop.edge")
        .joinpath("templates", name)
        .read_text(encoding="utf-8")
    )


def _write(path: Path, text: str) -> None:
    """UTF-8 with LF line endings on every OS (scripts must run on Linux)."""
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def _fill(text: str, values: Dict[str, str]) -> str:
    for key, value in values.items():
        text = text.replace("{" + key + "}", value)
    return text


def copy_runner(dst: Path) -> Path:
    """Copy run_on_pi.py somewhere (used by tests and CLI)."""
    path = Path(dst) / "run_on_pi.py"
    shutil.copyfile(
        str(resources.files("torchloop.edge").joinpath("templates", "run_on_pi.py")),
        path,
    )
    return path


Kind = Literal["linux", "pico", "hailo"]
