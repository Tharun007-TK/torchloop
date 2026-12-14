# Raspberry Pi

torchloop deploys to every current Raspberry Pi: the Linux boards (Pi 5, 4, 3 and
Zero 2 W), the Pico and Pico 2 microcontrollers, and the Pi 5 with a Hailo AI HAT+
or AI Kit. Each target gets the model plus everything needed to run it on the
device.

```python
from torchloop.edge import deploy_to_edge
```

## Choose a target

| Board | `target` | Runs with | Recommended quantization | You get |
|-------|----------|-----------|--------------------------|---------|
| Pi 5 | `"rpi5"` | LiteRT or ONNX Runtime | full int8 (`calibration_data`), or float32 | `.tflite` / `.onnx` + `run_on_pi.py` bundle |
| Pi 4 | `"rpi4"` (or `"rpi"`) | LiteRT or ONNX Runtime | full int8, or dynamic range | same |
| Pi 3 | `"rpi3"` | LiteRT or ONNX Runtime | full int8 | same |
| Zero 2 W | `"rpi_zero2w"` | LiteRT | full int8 (512 MB RAM) | same |
| Pico (RP2040) | `"rpi_pico"` | TensorFlow Lite Micro | full int8, **required** | Pico SDK project (`main.cpp`, `CMakeLists.txt`, model header) |
| Pico 2 (RP2350) | `"rpi_pico2"` | TensorFlow Lite Micro | full int8, **required** | same |
| Pi 5 + Hailo AI HAT+ / AI Kit | `"rpi5_hailo"` | HailoRT (`.hef`) | done by Hailo's compiler | ONNX + calibration set + compile script |

`calibration_data` is 100–200 typical inputs: a Tensor, numpy array or DataLoader.

## Pi 5, 4, 3 and Zero 2 W

```python
result = deploy_to_edge(
    model,
    target="rpi5",
    input_shape=(1, 3, 96, 96),
    output_path="pi/classifier.tflite",
    calibration_data=val_loader,     # full int8; leave out for dynamic range
)
print(result["bundle_files"])
```

The output folder is ready to copy to the Pi:

| File | What it is |
|------|------------|
| `classifier.tflite` | The model |
| `classifier.json` | Model card: input shape and layout, dtypes, int8 scales, board, runtime |
| `run_on_pi.py` | Standalone runner (only numpy + the runtime): `--input x.npy`, `--bench 100`, `--threads 4`, `--save y.npy` |
| `requirements-pi.txt` | The exact runtime to install for that OS |
| `README-pi.md` | Copy, install and run instructions |

On the Pi:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-pi.txt
python3 run_on_pi.py --input sample.npy   # input in PyTorch layout (N, C, H, W)
python3 run_on_pi.py --bench 100          # latency
```

`run_on_pi.py` reads the model card, so you always pass inputs in the PyTorch
layout; it converts them to the model's layout (NHWC for images, NWC for audio) and
handles int8 quantization of inputs and outputs.

### ONNX Runtime instead of LiteRT

Pass `runtime="onnxruntime"`, or give an output path ending in `.onnx`. The ONNX
model is checked against PyTorch with ONNX Runtime before it is written.

### 64-bit vs 32-bit Raspberry Pi OS

Check your OS with `getconf LONG_BIT`, and pass `os_bits=32` for a 32-bit OS.

| | 64-bit OS (default) | 32-bit OS |
|---|---|---|
| Runtime | `ai-edge-litert`, `onnxruntime` | `tflite-runtime==2.14.0` only (Python 3.11 or older, `numpy<2`) |
| float32 | works | works |
| full int8 (`calibration_data`) | works | works |
| dynamic range (int8 without calibration) | works | **broken**: wrong results or fails to load, so torchloop exports float32 and warns |
| ONNX Runtime | works | not available (`ValueError`) |

Pi 3, Pi 4, Pi 5 and Zero 2 W all support the 64-bit OS; use it if you can.

## Pico and Pico 2 (TensorFlow Lite Micro)

```python
result = deploy_to_edge(
    model,
    target="rpi_pico",              # or "rpi_pico2"
    input_shape=(1, 1, 49, 10),
    output_path="fw/kws.tflite",
    calibration_data=val_loader,     # required
)
print(result["firmware_dir"], result["tensor_arena_bytes"], result["fits_ram"])
```

torchloop writes a complete Pico SDK project in `fw/kws_rpi_pico/`:

- `kws_model_data.h`: the model as a C array;
- `main.cpp`: registers exactly the ops your model uses, sets `kTensorArenaSize`,
  quantizes inputs and dequantizes outputs with the model's real scales, and times
  each inference. Edit `read_input()` to feed sensor data;
- `CMakeLists.txt` and `README-pico.md`.

Build and flash:

```bash
sudo apt install cmake gcc-arm-none-eabi libnewlib-arm-none-eabi libstdc++-arm-none-eabi-newlib
git clone https://github.com/raspberrypi/pico-sdk
git -C pico-sdk submodule update --init lib/tinyusb
git clone https://github.com/raspberrypi/pico-tflmicro
export PICO_SDK_PATH=$PWD/pico-sdk PICO_TFLMICRO_PATH=$PWD/pico-tflmicro
cd fw/kws_rpi_pico
cmake -B build -DPICO_BOARD=pico && cmake --build build -j
```

Hold BOOTSEL, plug in the board and copy `build/kws_rpi_pico.uf2` to the drive that
appears. The serial port prints the prediction and latency.

**Fit check.** The result includes `flash_needed_bytes`, `ram_needed_bytes`,
`fits_flash` and `fits_ram`. These add the firmware's own size, measured by building
the generated project in CI (about 145 KB of flash and 10 KB of RAM on both boards;
torchloop budgets 160 KB, plus 12 KB RAM on the Pico and 16 KB on the Pico 2), to
the model and tensor arena. CI fails if a real build ever needs more than predicted. torchloop warns when a model doesn't fit.

**Tensor arena.** With the optional `tflite-micro` package (Linux x86_64 only:
`pip install "torchloop[pico]"`), the arena is measured by running the model in
TensorFlow Lite Micro (`arena_source="tflite-micro"`). Otherwise it is estimated from
the model's tensor lifetimes (`arena_source="estimate"`); the estimate is calibrated
to come out above the measured value.

!!! warning "Unsupported layers"
    If the model uses an op TensorFlow Lite Micro has no kernel for, `deploy_to_edge`
    raises a `ValueError` that names it. Run
    [`check_ops`](export-and-edge.md#check-ops-before-converting) first to find the
    PyTorch layer.

## Pi 5 + Hailo AI HAT+ / AI Kit

```python
result = deploy_to_edge(
    model,
    target="rpi5_hailo",
    input_shape=(1, 3, 224, 224),     # 4D image input, static shape
    output_path="hailo/detector.onnx",
    calibration_data=calib_images,    # 64-1024 real images
    hailo_arch="hailo8l",             # "hailo8l" | "hailo8" | "hailo10h"
)
```

| `hailo_arch` | Hardware | Dataflow Compiler |
|--------------|----------|-------------------|
| `"hailo8l"` | AI HAT+ 13 TOPS, AI Kit | 3.x |
| `"hailo8"` | AI HAT+ 26 TOPS | 3.x |
| `"hailo10h"` | AI HAT+ 2 | 5.x |

torchloop writes the ONNX model (opset 17, classic exporter, static batch 1), the
calibration set in the channels-last layout Hailo expects, a
`compile_<name>_<arch>.sh` script and `README-hailo.md`.

1. On an **x86_64 Linux PC** with Hailo's Dataflow Compiler installed, run the script.
   It produces the `.hef` file.
2. On the **Pi 5**, install `hailo-all` and check the model with
   `hailortcli run detector.hef`.

!!! note
    The Hailo compiler runs only on x86_64 Linux and is downloaded from Hailo, so
    torchloop cannot run or verify this step. If the parser asks for end node
    names, add `--end-node-names` to the parser line in the script.

## Tested setups

- **Linux boards:** the generated bundles run on native 64-bit ARM in CI, with
  Python 3.13 (what Raspberry Pi OS Trixie ships).
- **Pico and Pico 2:** a weekly CI job generates both projects, builds them with
  `arm-none-eabi-gcc`, pico-sdk and pico-tflmicro, and checks the arena estimate
  against TensorFlow Lite Micro. They haven't been run on physical boards by the
  torchloop CI.
- **Hailo:** the files are generated and unit-tested; the Hailo compiler itself is
  not run.
