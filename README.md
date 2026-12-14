<p align="center">
  <img src="https://raw.githubusercontent.com/Tharun007-TK/torchloop/main/docs/assets/logo.svg" alt="torchloop logo" width="72">
</p>

<h1 align="center">torchloop</h1>

<p align="center">
  Lightweight PyTorch utilities for training, evaluation and export to ONNX, TFLite and CoreML,
  including real int8 models for microcontrollers. No framework lock-in.
</p>

<p align="center">
  <a href="https://github.com/Tharun007-TK/torchloop/actions/workflows/ci.yml"><img src="https://github.com/Tharun007-TK/torchloop/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/torchloop/"><img src="https://img.shields.io/pypi/v/torchloop" alt="PyPI"></a>
  <a href="https://pypi.org/project/torchloop/"><img src="https://img.shields.io/pypi/pyversions/torchloop" alt="Python versions"></a>
  <a href="https://tharun007-tk.github.io/torchloop/"><img src="https://img.shields.io/badge/docs-online-2160e0" alt="Documentation"></a>
  <a href="https://github.com/Tharun007-TK/torchloop/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

<p align="center">
  <a href="https://tharun007-tk.github.io/torchloop/"><b>Documentation</b></a> ·
  <a href="https://tharun007-tk.github.io/torchloop/installation/">Installation</a> ·
  <a href="https://tharun007-tk.github.io/torchloop/getting-started/">Quickstart</a> ·
  <a href="https://tharun007-tk.github.io/torchloop/export-and-edge/">Export &amp; edge guide</a> ·
  <a href="https://tharun007-tk.github.io/torchloop/raspberry-pi/">Raspberry Pi</a> ·
  <a href="https://tharun007-tk.github.io/torchloop/api/trainer/">API reference</a> ·
  <a href="https://tharun007-tk.github.io/torchloop/changelog/">Release notes</a>
</p>

---

torchloop handles the work around your model: the training loop, evaluation, and
export to ONNX, TFLite and CoreML, including full-int8 TFLite models that run on
microcontrollers with TensorFlow Lite Micro. It works with any `nn.Module`, with no
subclassing and no framework lock-in.

> **Latest release: 0.5.2.** It includes 0.5.1's steadier accuracy check after export
> (`relative_error` is now the error as a share of the PyTorch output range) and
> **0.5.0's Raspberry Pi support**: ready-to-run bundles for the Pi 5, 4, 3 and Zero 2 W,
> ready-to-build firmware for the Pico and Pico 2, and the Pi 5 with a Hailo AI HAT+.
> See the [Raspberry Pi guide](https://tharun007-tk.github.io/torchloop/raspberry-pi/) and
> the [release notes](https://tharun007-tk.github.io/torchloop/changelog/).

## Installation

```bash
pip install torchloop
```

One install covers training, evaluation, export and edge deployment.

| Python | TFLite converter | TensorFlow |
|--------|------------------|------------|
| 3.12, 3.13 | onnx2tf 2.x, writes `.tflite` directly | not installed (about 2 GB smaller) |
| 3.10, 3.11 | onnx2tf 1.x through TensorFlow | installed (~2 GB) |

- **GPU users:** install your CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) first.
- **Optional extras:** `pip install "torchloop[tensorflow]"` adds the TensorFlow fallback
  converter on 3.12+; `pip install "torchloop[logging]"` adds W&B and MLflow.
- **numpy:** onnx2tf 2.x pins `numpy==2.2.6`, so pip may change your numpy version.
- **Check your setup:** `torchloop doctor` prints your versions and the TFLite backend in use.

Full details: [Installation guide](https://tharun007-tk.github.io/torchloop/installation/).

### Use-case imports

`import torchloop` loads nothing heavy. Import only what you need:

| Use case | Import |
|----------|--------|
| Training | `from torchloop import Trainer` |
| Evaluation | `from torchloop import Evaluator` |
| Export (ONNX / TFLite) | `from torchloop import Exporter` |
| Edge & MCU | `from torchloop.edge import deploy_to_edge, estimate_model, to_c_array` |
| Logging | `from torchloop.callbacks import WandBLogger, MLflowLogger` |

## What's included

| Module | What it does |
|--------|--------------|
| [`Trainer`](https://tharun007-tk.github.io/torchloop/api/trainer/) | Training loop with early stopping, AMP, LR schedulers, gradient accumulation and clipping, checkpoints and resume |
| [`Evaluator`](https://tharun007-tk.github.io/torchloop/api/evaluator/) | Classification report, confusion matrix, per-class F1, ROC-AUC and top-k accuracy, also for exported `.tflite` / `.onnx` models |
| [Callbacks](https://tharun007-tk.github.io/torchloop/api/callbacks/) | Hooks into training, plus Weights & Biases and MLflow loggers |
| [`Exporter`](https://tharun007-tk.github.io/torchloop/api/exporter/) | PyTorch to ONNX and TFLite (float32, float16, full int8) |
| [`torchloop.edge`](https://tharun007-tk.github.io/torchloop/api/edge/) | Deployment to ESP32, Raspberry Pi (Pi 5/4/3/Zero 2 W, Pico, Hailo), Jetson, Android and iOS, firmware headers and resource estimates |

## Quick example

### Train

```python
import torch
from torchloop import Trainer

trainer = Trainer(
    model,
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
    criterion=torch.nn.CrossEntropyLoss(),
    device="cuda",
    use_amp=True,
    accumulate_steps=4,
    clip_grad_norm=1.0,
    patience=10,                         # early stopping
)
history = trainer.fit(train_loader, val_loader, epochs=50)
trainer.save("best.pt")                  # weights
trainer.save_checkpoint("ckpt.pt")       # resume later: fit(..., resume_from="ckpt.pt")
```

### Evaluate

```python
from torchloop import Evaluator

ev = Evaluator(model)
results = ev.report(val_loader, class_names=["cat", "dog", "bird"])
print(results["accuracy"], results["macro_f1"], results["roc_auc"])

fig = ev.confusion_matrix(val_loader, class_names=["cat", "dog", "bird"])
fig.savefig("confusion_matrix.png")
```

### Export

```python
from torchloop import Exporter

exp = Exporter(model, input_shape=(1, 3, 224, 224))
exp.to_onnx("model.onnx")                                    # opset 18, one file
exp.to_tflite("model.tflite", quantize=True, calibration_data=val_loader)  # full int8
```

### Deploy to a microcontroller

```python
from torchloop import Evaluator
from torchloop.edge import deploy_to_edge, estimate_model

stats = estimate_model(model, (1, 1, 49, 10), target_device="esp32", dtype="int8")
print(stats["fits_flash"], stats["fits_ram"], stats["macs"])

result = deploy_to_edge(
    model,
    target="esp32",
    input_shape=(1, 1, 49, 10),
    output_path="kws.tflite",
    calibration_data=val_loader,         # real full-int8 for TensorFlow Lite Micro
)
# kws.tflite + kws.h (C array) + kws.json (model card)
print(result["input_scale"], result["input_zero_point"], result["tensor_arena_bytes"])

# accuracy of the quantized model
print(Evaluator.from_tflite("kws.tflite").report(val_loader)["accuracy"])
```

The [Export & edge guide](https://tharun007-tk.github.io/torchloop/export-and-edge/)
covers converter backends, op checks, an Arduino / ESP-IDF firmware snippet and model
cards.

## Supported targets

| Target | Artifact |
|--------|----------|
| `esp32` | full-int8 `.tflite` + C header `.h` + model card `.json` |
| `android` | `.tflite` + model card |
| `rpi5`, `rpi4`, `rpi3`, `rpi_zero2w` | `.tflite` or `.onnx` + a `run_on_pi.py` bundle for Raspberry Pi OS (64- or 32-bit) |
| `rpi_pico`, `rpi_pico2` | full-int8 `.tflite` + a ready-to-build Pico SDK firmware project |
| `rpi5_hailo` | ONNX + calibration set + compile script for the Hailo AI HAT+ / AI Kit |
| `jetson` | `.onnx`, checked against PyTorch with onnxruntime |
| `ios` | `.mlpackage` (ML Program, iOS 15+), macOS only |

## Requirements

- Python 3.10 or later (3.12+ needs no TensorFlow)
- PyTorch 2.1 or later
- Linux, macOS or Windows. The iOS / CoreML target needs macOS.

## Design principles

- **No lock-in:** works with any `nn.Module`. No subclassing required.
- **Small surface area:** a few focused tools, not a framework.
- **You own the model:** torchloop wraps your loop and never changes your model; exports
  restore its training mode and device.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the dev setup
(`pip install -e . && pip install --group dev`), tests and the PR workflow. When you
report a bug, please include the output of `torchloop doctor`.

## Roadmap

- [x] `v0.1.0`: Trainer, Evaluator, Exporter
- [x] `v0.2.0`: LR scheduler support, mixed precision (AMP)
- [x] `v0.2.1`: Gradient accumulation and callbacks
- [x] `v0.2.2`: Edge submodule
- [x] `v0.3.0`: W&B / MLflow hooks and CoreML export
- [x] `v0.4.0`: Single install, real full-int8 for microcontrollers, C headers, op checks, `torchloop doctor`
- [x] `v0.5.0`: Raspberry Pi support (Pi 5/4/3/Zero 2 W, Pico / Pico 2 firmware, Pi 5 + Hailo)
- [x] `v0.5.1`: Accuracy check reports error as a share of the output range
- [ ] Model pruning utilities

## License

[MIT](LICENSE)
