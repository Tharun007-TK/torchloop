# torchloop

> Lightweight PyTorch utility library for training, evaluation, and TFLite export — without the framework lock-in.

[![CI](https://github.com/Tharun007-TK/torchloop/actions/workflows/ci.yml/badge.svg)](https://github.com/Tharun007-TK/torchloop/actions)
[![PyPI](https://img.shields.io/pypi/v/torchloop)](https://pypi.org/project/torchloop/)
[![Python](https://img.shields.io/pypi/pyversions/torchloop)](https://pypi.org/project/torchloop/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## The Problem

You write the same PyTorch training loop in every project. Same checkpoint logic. Same metric assembly. Same TFLite export steps. It's tedious and inconsistent.

`torchloop` abstracts exactly that — nothing more.

---

## Install

```bash
pip install torchloop
```

One install covers training, evaluation, ONNX/TFLite export and edge/microcontroller
deployment. Python 3.12+ gives the smallest install (no TensorFlow); on 3.10/3.11
TensorFlow (~2 GB) comes along for the TFLite converter. GPU users: install your CUDA
build of PyTorch first. onnx2tf 2.x pins `numpy==2.2.6`, so pip may change your numpy.

- Optional TensorFlow fallback converter on 3.12+: `pip install "torchloop[tensorflow]"`
- W&B / MLflow callbacks use the libraries you already have, or `pip install "torchloop[logging]"`
- Check your setup (and include it in bug reports): `torchloop doctor`

### Use-case imports

| Use case | Import |
|----------|--------|
| Training | `from torchloop import Trainer` |
| Evaluation | `from torchloop import Evaluator` |
| Export | `from torchloop import Exporter` |
| Edge & MCU | `from torchloop.edge import deploy_to_edge, estimate_model, to_c_array` |
| Logging | `from torchloop.callbacks import WandBLogger, MLflowLogger` |

Contributors: `pip install -e . && pip install --group dev`

---

## Usage

### Training

```python
from torchloop import Trainer

trainer = Trainer(
    model,
    optimizer=torch.optim.Adam(model.parameters()),
    criterion=torch.nn.CrossEntropyLoss(),
    device="cuda",
    use_amp=True,
    accumulate_steps=4,
    clip_grad_norm=1.0,
    patience=5,          # early stopping
)

history = trainer.fit(train_loader, val_loader, epochs=30)
trainer.save("best.pt")                    # weights
trainer.save_checkpoint("ckpt.pt")         # resume later: fit(..., resume_from="ckpt.pt")
```

### Evaluation

```python
from torchloop import Evaluator

ev = Evaluator(model, device="cuda")
results = ev.report(val_loader, class_names=["No Damage", "Minor", "Major", "Destroyed"])
# prints sklearn classification report

fig = ev.confusion_matrix(val_loader)
fig.savefig("cm.png")

per_class = ev.f1_per_class(val_loader)
# {'No Damage': 0.91, 'Minor': 0.78, ...}
```

### Export

```python
from torchloop import Exporter

exp = Exporter(model, input_shape=(1, 3, 224, 224))
exp.to_onnx("model.onnx")
exp.to_tflite("model.tflite", quantize=True, calibration_data=val_loader)  # full int8
```

### Edge Deployment

```python
from torchloop.edge import deploy_to_edge, estimate_model

stats = estimate_model(model, (1, 1, 49, 10), target_device="esp32", dtype="int8")
print(stats["fits_flash"], stats["fits_ram"], stats["macs"])

result = deploy_to_edge(
    model,
    target="esp32",
    input_shape=(1, 1, 49, 10),
    output_path="model.tflite",
    calibration_data=val_loader,   # real int8 for TensorFlow Lite Micro
)
# model.tflite + model.h (C array) + model.json (model card)
print(result["input_scale"], result["input_zero_point"], result["tensor_arena_bytes"])
```

See [Export & Edge](docs/export-and-edge.md) for firmware snippets, op checks and
evaluating the quantized model.

---

## Design Principles

- **No lock-in**: Works with any nn.Module. No subclassing required.
- **Minimal surface area**: Three modules. That's it.
- **You own the model**: torchloop wraps your loop, doesn't replace your architecture.

---

## Roadmap

- [x] `v0.1.0` — Trainer, Evaluator, Exporter
- [x] `v0.2.0` — LR scheduler support, mixed precision (AMP)
- [x] `v0.2.1` — Gradient accumulation + callbacks
- [x] `v0.2.2` — Edge submodule
- [x] `v0.3.0` — W&B / MLflow hooks + CoreML export
- [x] `v0.4.0` — Single install, real full-int8 for microcontrollers, C headers, op checks, `torchloop doctor`
- [ ] Model pruning utilities

---

## License

MIT
