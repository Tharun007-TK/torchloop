# Changelog

All notable changes to torchloop are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).  
Versioning follows [Semantic Versioning](https://semver.org/).

---

## [0.5.2] - 2026-12-14

Documentation release; no changes to the library code.

### Changed
- The README published on PyPI now announces 0.5.1 (the steadier accuracy check)
  alongside 0.5.0's Raspberry Pi support, and the roadmap lists 0.5.1.

---

## [0.5.1] - 2026-12-14

### Changed
- `relative_error` (TFLite and ONNX checks) is now the max absolute error as a
  share of the PyTorch output range (max minus min), instead of the largest
  absolute output. It no longer overstates the error when outputs are all near
  zero: the example script's barely-trained model went from 56% to 12.7%. The
  5% warning and TensorFlow-fallback threshold now apply to this measure.

---

## [0.5.0] - 2026-12-14

### Added
- **Raspberry Pi targets** for `deploy_to_edge`:
  - `rpi5`, `rpi4`, `rpi3`, `rpi_zero2w` (`rpi` stays as an alias of `rpi4`): a
    `.tflite` or `.onnx` model plus a ready-to-copy bundle (`run_on_pi.py`,
    `requirements-pi.txt`, `README-pi.md`, model card). New `os_bits` and
    `runtime` parameters; 32-bit Raspberry Pi OS never gets dynamic-range models
    (they give wrong results with tflite-runtime 2.14).
  - `rpi_pico`, `rpi_pico2`: full-int8 TensorFlow Lite Micro model plus a
    ready-to-build Pico SDK project (model header, `main.cpp` with exactly the
    model's ops, measured or estimated tensor arena, `CMakeLists.txt`), with
    flash/RAM fit checks.
  - `rpi5_hailo`: ONNX (opset 17), NHWC calibration set and a Dataflow Compiler
    script for the Hailo AI HAT+ / AI Kit (`hailo_arch`).
- `torchloop.edge.firmware`: TFLite Micro op resolver map, `measure_tflm_arena`
  (with the optional `tflite-micro` package, `pip install "torchloop[pico]"`),
  `model_ops`, `write_c_header`.
- CI: native ARM64 job running the Raspberry Pi bundles (Python 3.13), and a
  weekly job that builds the generated Pico / Pico 2 firmware with the real
  toolchain.
- Docs: Raspberry Pi guide.

### Fixed
- `int8_io=False` returned the int8-I/O model: the output lookup for
  `*_integer_quant.tflite` also matched `*_full_integer_quant.tflite`.
- onnx2tf's console output (~90 KB of progress bars per export) is captured and
  logged at DEBUG; the last lines are included in the error if conversion fails.
- The microcontroller tensor arena estimate now includes TensorFlow Lite Micro's
  bookkeeping, and is measured exactly when `tflite-micro` is installed.
- Python 3.10/3.11: `onnx` is capped below 1.20, which removed a helper that
  onnx2tf 1.x (the converter on those versions) needs; upgrading onnx broke every
  TFLite export there. Found by the weekly latest-dependencies CI job.
- TensorFlow's C++ log lines during conversion are captured too (logged at DEBUG).
- Pico fit check: firmware flash overhead set from real CI builds (~145 KB on
  both boards; the RP2040 figure was 34 KB too low).

---

## [0.4.1] - 2026-12-14

Documentation and CI release; no changes to the library code.

### Changed
- README rewritten to match the documentation site, with links to the live docs
  (this release publishes it to PyPI).
- Documentation site redesign: full navigation tree in the sidebar grouped by
  section, breadcrumbs, an "On this page" column, a card-based landing page,
  a release banner, light and dark themes, edit-this-page links, footer links and
  cleaner API reference pages. The docs build now runs in strict mode.

### Added
- CI: a macOS job that runs the real CoreML export tests (float32, float16,
  int8 weights and legacy `.mlmodel`), comparing predictions with PyTorch.

---

## [0.4.0] - 2026-12-13

### Changed
- **One install**: `pip install torchloop` now brings ONNX, ONNX Runtime, onnxscript,
  LiteRT and onnx2tf. Python 3.12+ uses onnx2tf 2.x and needs **no TensorFlow**
  (~2 GB smaller); 3.10/3.11 use onnx2tf 1.x with TensorFlow. The `export`/`edge`
  extras are kept empty for old install commands; new `tensorflow` extra (fallback
  converter on 3.12+); `logging` extra (wandb, mlflow) is no longer in the main install.
- Requires Python >= 3.10; tested on 3.10–3.13. The `torch<2.6` pin is removed.
- `import torchloop` is lazy (PEP 562): it no longer imports torch, ONNX, TensorFlow,
  matplotlib, scikit-learn, wandb or mlflow.
- Dev tools moved to a PEP 735 `dev` dependency group (`pip install --group dev`).
- ONNX export uses opset 18 and writes one self-contained file (no `.onnx.data`).
- `MLflowLogger` / `WandBLogger` import their library once, at construction.

### Fixed
- `deploy_to_edge(target="esp32", quantize_type="int8")` produced dynamic-range
  quantization (float32 activations and I/O) that TensorFlow Lite Micro cannot run.
  It now produces real full-int8 from `calibration_data` (required for microcontrollers).
- `pip install torchloop[edge]` failed (`tensorflow-lite-runtime` does not exist).
- onnx2tf 2.x broke every TFLite export (no SavedModel written).
- Importing onnx2tf silenced all warnings in the process; onnx2tf wrote files to (and
  downloaded calibration data into) the current folder; `Exporter.to_tflite` left a
  `_tflite_savedmodel_tmp/` folder behind.
- iOS export always crashed with coremltools >= 7; it now saves a valid `.mlpackage`
  (ML Program, iOS 15+) and supports float16 / int8-weight quantization.
- Exports, `estimate_model` and `Evaluator` no longer leave the model in eval mode
  or on another device.
- `estimate_model`: Linear FLOPs ignored extra input dimensions (50x too low for
  `(1, 50, 16)`); hooks leaked when the forward pass raised.
- `Trainer`: average loss used `len(dataset)` (wrong with `drop_last`, samplers,
  `Subset`, DDP); AMP was disabled for `"cuda:0"` / `torch.device`; deprecated
  `torch.cuda.amp` APIs; the last partial gradient-accumulation step was too small;
  callbacks could not stop training; `on_train_end` did not run on errors;
  `torch.load` without `weights_only=True`.
- `Evaluator`: crashed when a class was missing from the data; single-logit binary
  models always predicted class 0; one-hot targets broke.
- `dynamic_axes` were applied to output axes the output does not have.
- The torch >= 2.9 ONNX exporter's progress output crashed on non-UTF-8 Windows consoles.

### Added
- `torchloop.edge.tflite`: one ONNX → TFLite pipeline (`direct` / `tensorflow`
  backends, automatic fallback), input layout detection, calibration helpers and a
  numerical check against PyTorch (`max_abs_error`, `relative_error`).
- Result dicts report what was really applied: quantization, backend, layout, I/O
  dtypes, shapes, scales and zero points.
- Microcontroller firmware output: `to_c_array` (`.h` C array), `estimate_tensor_arena`,
  device profiles (esp32, esp32s3, rp2040, stm32f4, stm32h7, nrf52840,
  arduino_nano33_ble) with flash/RAM fit checks.
- `check_ops`: lists ops the converter can't handle, mapped to PyTorch module names;
  warning for ops outside the TensorFlow Lite Micro int8 set.
- Model card `<artifact>.json` next to every deployed artifact (with optional
  `class_names` and `normalization`).
- `torchloop doctor` CLI and `torchloop.doctor()`.
- `estimate_model`: MACs, Conv1d/3d, depthwise, ConvTranspose, LSTM/GRU, attention,
  norm and pooling layers, measured peak activation memory, `dtype` (int8/float16/float32).
- `Trainer`: `clip_grad_norm`, `save_checkpoint` / `fit(resume_from=...)`,
  `stop_training` flag, `on_epoch_begin` / `on_batch_end` hooks, dict and
  `(inputs, targets, *extra)` batches, CPU bf16 autocast.
- `Evaluator`: cached `evaluate()`, ROC-AUC, top-k accuracy, `threshold`, `num_classes`,
  and `Evaluator.from_tflite` / `from_onnx` to measure the accuracy of exported models.
- CI: Python 3.10–3.13, a TensorFlow-fallback job, and a weekly job against the newest
  converter releases.

---

## [0.3.0] - 2026-03-31

### Added
- Callback system with abstract `Callback` base class
- `WandBLogger` callback for Weights & Biases integration
- `MLflowLogger` callback for MLflow experiment tracking
- `callbacks` optional dependency group: `pip install torchloop[logging]`
- Edge deployment utilities (`torchloop.edge`)
- FLOPs and parameter estimation (`torchloop.edge.estimate`)
- MkDocs documentation site

### Changed
- `Trainer` now accepts `callbacks: list[Callback]` parameter
- `Trainer.fit()` triggers `on_train_begin`, `on_epoch_end`, `on_train_end` hooks

---

## [0.2.0] - 2026-03-28

### Added
- LR scheduler support in `Trainer` — any `torch.optim.lr_scheduler`
- `ReduceLROnPlateau` handled automatically (passes `val_loss`)
- Automatic Mixed Precision (AMP) via `amp=True` flag — CUDA only
- LR logged per epoch in `history["lr"]`

### Changed
- `Trainer.__init__` now accepts `scheduler` and `amp` parameters
- Training log now includes current LR per epoch

---

## [0.1.0] - 2026-03-27

### Added
- `Trainer` — PyTorch training loop with early stopping and checkpointing
- `Evaluator` — classification report, confusion matrix, per-class F1
- `Exporter` — PyTorch → ONNX → TFLite export pipeline
- CI via GitHub Actions across Python 3.9, 3.10, 3.11
- PyPI trusted publishing via OIDC
