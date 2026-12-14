---
title: torchloop documentation
hide:
  - toc
---

# torchloop documentation

<p class="tl-lead">
torchloop is a lightweight PyTorch library for the work around your model: the
training loop, evaluation, and export to ONNX, TFLite and CoreML, including real
int8 models for microcontrollers. It works with any <code>nn.Module</code>, with no
subclassing and no framework lock-in.
</p>

[Get started](installation.md){ .md-button .md-button--primary }
[Quickstart](getting-started.md){ .md-button }
[View on GitHub](https://github.com/Tharun007-TK/torchloop){ .md-button }

## Start here

<div class="grid cards" markdown>

-   :material-download-outline:{ .lg .middle } **Installation**

    ---

    One `pip install torchloop` for training, evaluation, export and edge
    deployment. Python 3.10 to 3.13.

    [:octicons-arrow-right-24: Install torchloop](installation.md)

-   :material-school-outline:{ .lg .middle } **Quickstart**

    ---

    Train a model, evaluate it and export it in a few lines, with schedulers,
    AMP, early stopping and checkpoints.

    [:octicons-arrow-right-24: Follow the quickstart](getting-started.md)

-   :material-chip:{ .lg .middle } **Export & edge deployment**

    ---

    Full-int8 TFLite for ESP32 and other microcontrollers, C headers, tensor
    arena sizes, op checks, ONNX and CoreML.

    [:octicons-arrow-right-24: Deploy to a device](export-and-edge.md)

-   :material-raspberry-pi:{ .lg .middle } **Raspberry Pi**

    ---

    Pi 5, 4, 3 and Zero 2 W bundles, Pico and Pico 2 firmware projects, and
    Pi 5 + Hailo AI HAT+.

    [:octicons-arrow-right-24: Deploy to a Raspberry Pi](raspberry-pi.md)

-   :material-book-open-variant:{ .lg .middle } **API reference**

    ---

    Every class and function: `Trainer`, `Evaluator`, callbacks, `Exporter`
    and the `torchloop.edge` module.

    [:octicons-arrow-right-24: Browse the API](api/trainer.md)

</div>

## What's included

| Module | What it does |
|--------|--------------|
| [`Trainer`](api/trainer.md) | Training loop with early stopping, AMP, LR schedulers, gradient accumulation and clipping, checkpoints and resume |
| [`Evaluator`](api/evaluator.md) | Classification report, confusion matrix, per-class F1, ROC-AUC and top-k accuracy, also for exported `.tflite` / `.onnx` models |
| [Callbacks](api/callbacks.md) | Hooks into training, plus Weights & Biases and MLflow loggers |
| [`Exporter`](api/exporter.md) | PyTorch to ONNX and TFLite (float32, float16, full int8) |
| [`torchloop.edge`](api/edge.md) | Deployment to ESP32, Raspberry Pi (Pi 5/4/3/Zero 2 W, Pico, Hailo), Jetson, Android and iOS, firmware headers and resource estimates |

## A quick example

=== "Train"

    ```python
    import torch
    from torchloop import Trainer

    trainer = Trainer(
        model,
        optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
        criterion=torch.nn.CrossEntropyLoss(),
        device="cuda",
        use_amp=True,
        patience=10,          # early stopping
    )
    history = trainer.fit(train_loader, val_loader, epochs=50)
    trainer.save("best.pt")
    ```

=== "Evaluate"

    ```python
    from torchloop import Evaluator

    ev = Evaluator(model)
    results = ev.report(val_loader, class_names=["cat", "dog", "bird"])
    fig = ev.confusion_matrix(val_loader)
    ```

=== "Deploy to ESP32"

    ```python
    from torchloop.edge import deploy_to_edge

    result = deploy_to_edge(
        model,
        target="esp32",
        input_shape=(1, 1, 49, 10),
        output_path="kws.tflite",
        calibration_data=val_loader,   # real full-int8 for TensorFlow Lite Micro
    )
    # kws.tflite + kws.h (C array) + kws.json (model card)
    ```

## Requirements

- Python 3.10 or later (3.12+ needs no TensorFlow, about 2 GB smaller)
- PyTorch 2.1 or later
- Linux, macOS or Windows. The iOS / CoreML target needs macOS.

!!! tip "Latest release: 0.5.2"
    It includes 0.5.1's steadier accuracy check after export: `relative_error` is
    now the error as a share of the PyTorch output range (see
    [Export & edge](export-and-edge.md#tflite-export)).

    And **0.5.0's Raspberry Pi support**: ready-to-run bundles for the Pi 5, 4, 3
    and Zero 2 W, ready-to-build firmware for the Pico and Pico 2, and the Pi 5 with
    a Hailo AI HAT+. See the [Raspberry Pi guide](raspberry-pi.md) and the
    [release notes](changelog.md).
