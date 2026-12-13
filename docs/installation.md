# Installation

## Requirements

- Python 3.10+ (3.12+ recommended: smallest install, no TensorFlow)
- PyTorch 2.1+

## Install

One command installs everything for training, evaluation, ONNX/TFLite export and
edge/microcontroller deployment:

```bash
pip install torchloop
```

!!! tip "GPU users: install your CUDA PyTorch first"
    `pip install torchloop` pulls in the default PyTorch wheel. For a specific CUDA
    (or a CPU-only, ~4 GB smaller) build, install torch from
    [pytorch.org](https://pytorch.org/get-started/locally/) first, then
    `pip install torchloop`.

### What gets installed, by Python version

| Python | TFLite converter | TensorFlow |
|--------|------------------|------------|
| 3.12, 3.13 | onnx2tf 2.x, writes `.tflite` directly | **not installed** (about 2 GB smaller) |
| 3.10, 3.11 | onnx2tf 1.x through TensorFlow | installed (~2 GB) |

On Python 3.12+ you can add TensorFlow as an optional fallback converter. torchloop
uses it automatically when the TensorFlow-free converter fails or is less accurate
for your model:

```bash
pip install "torchloop[tensorflow]"
```

!!! note "numpy pin"
    onnx2tf 2.x pins exact versions of some dependencies (for example
    `numpy==2.2.6`), so pip may change the numpy version in your environment.
    `torchloop doctor` reports this.

### Logging integrations (optional)

`MLflowLogger` and `WandBLogger` use the `mlflow` / `wandb` packages you already
have. If you don't have them:

```bash
pip install "torchloop[logging]"
```

Old commands such as `pip install torchloop[edge]` or `torchloop[export]` still
work; those extras are now empty because everything is in the main install.

## Use-case imports

Import only what you need. `import torchloop` itself loads nothing heavy.

| Use case | Import |
|----------|--------|
| Training | `from torchloop import Trainer` |
| Evaluation | `from torchloop import Evaluator` |
| Export (ONNX / TFLite) | `from torchloop import Exporter` |
| Edge & MCU | `from torchloop.edge import deploy_to_edge, estimate_model, to_c_array` |
| Logging | `from torchloop.callbacks import WandBLogger, MLflowLogger` |

## Verify install

```bash
torchloop doctor
```

It prints the Python, torch (CPU/CUDA build), ONNX, onnx2tf, LiteRT, TensorFlow and
coremltools versions, and which TFLite backend torchloop will use.

## Contributor setup

```bash
pip install -e .
pip install --group dev     # pip >= 25.1, or: uv sync
```
