# Export & Edge Deployment

Export your trained PyTorch models to multiple formats and deploy them to edge
devices, including microcontrollers. Your model is never changed by an export: its
training flag and device are restored afterwards.

---

## Model Export

### ONNX Export

```python
from torchloop import Exporter

exp = Exporter(model, input_shape=(1, 3, 224, 224))
exp.to_onnx("model.onnx")          # opset 18, one self-contained file
```

The ONNX file holds its weights (no separate `.onnx.data` file), so you can copy
just the `.onnx` to a Jetson or server.

### TFLite Export

```python
exp = Exporter(model, input_shape=(1, 3, 224, 224))

exp.to_tflite("model.tflite")                                  # float32
exp.to_tflite("model_fp16.tflite", quantize=True, quantize_type="float16")
exp.to_tflite("model_int8.tflite", quantize=True, calibration_data=val_loader)
print(exp.last_result)    # quantization applied, layout, scales, error vs PyTorch
```

`calibration_data` can be a Tensor, numpy array, DataLoader or any iterable of
batches (only the inputs of `(x, y)` batches are used, up to 200 samples).

| What you pass | What you get |
|---------------|--------------|
| `quantize=False` | float32 |
| `quantize=True, quantize_type="float16"` | float16 weights |
| `quantize=True` **with** `calibration_data` | **full int8**: weights, activations and input/output |
| `quantize=True` **without** `calibration_data` | dynamic range only: int8 weights, float32 activations (warns) |

After every TFLite export torchloop runs a few samples through both PyTorch and the
`.tflite` and reports `max_abs_error` and `relative_error`: the largest absolute
difference, as a share of the range of the PyTorch outputs (max minus min). If the
error is above 5% of the range, it warns (and retries with the TensorFlow backend
when that is installed).

#### Converter backends

| `tflite_backend` | How | When |
|------------------|-----|------|
| `"auto"` (default) | picks below | |
| `"direct"` | onnx2tf 2.x writes the `.tflite`; **no TensorFlow** | Python 3.12+ |
| `"tensorflow"` | onnx2tf → SavedModel → `tf.lite.TFLiteConverter` | Python 3.10/3.11, or 3.12+ with `torchloop[tensorflow]` |

---

## Edge Deployment

### Resource Estimation

```python
from torchloop.edge import estimate_model

stats = estimate_model(model, (1, 1, 49, 10), target_device="esp32", dtype="int8")
print(stats["macs"], stats["flops"])
print(stats["peak_activation_bytes"])       # measured from a real forward pass
print(stats["fits_flash"], stats["fits_ram"])
print(stats["estimated_latency_ms"])        # rough estimate only
```

Counts Conv1d/2d/3d (including depthwise), ConvTranspose, Linear (on any input
rank), LSTM/GRU, MultiheadAttention, normalization and pooling layers.

| `target_device` | Flash | SRAM |
|-----------------|-------|------|
| `esp32` | 4 MB | 520 KB |
| `esp32s3` | 8 MB | 512 KB + 8 MB PSRAM |
| `rp2040` | 2 MB | 264 KB |
| `stm32f4` | 1 MB | 192 KB |
| `stm32h7` | 2 MB | 1 MB |
| `nrf52840` | 1 MB | 256 KB |
| `rpi`, `jetson`, `desktop` | n/a | n/a |

### Deploy to a Target Device

```python
from torchloop.edge import deploy_to_edge

result = deploy_to_edge(
    model,
    target="esp32",
    input_shape=(1, 1, 49, 10),
    output_path="kws.tflite",
    calibration_data=val_loader,         # required for microcontrollers
    class_names=["yes", "no", "silence"],
    normalization={"mean": [0.0], "std": [1.0]},
)
```

| Target | Artifact |
|--------|----------|
| `esp32` | full-int8 `.tflite` + C header `.h` + model card `.json` |
| `android` | `.tflite` + model card |
| `rpi5`, `rpi4` (`rpi`), `rpi3`, `rpi_zero2w` | `.tflite` or `.onnx` + `run_on_pi.py` bundle, see [Raspberry Pi](raspberry-pi.md) |
| `rpi_pico`, `rpi_pico2` | full-int8 `.tflite` + Pico SDK firmware project, see [Raspberry Pi](raspberry-pi.md) |
| `rpi5_hailo` | ONNX + calibration set + Hailo compile script, see [Raspberry Pi](raspberry-pi.md) |
| `jetson` | `.onnx` (checked against PyTorch with onnxruntime) + model card |
| `ios` | `.mlpackage` (ML Program, iOS 15+; `.mlmodel` for the legacy format), macOS only |

The result dict reports what was **really** produced: `quantization`
(`float32` / `float16` / `dynamic_range` / `full_integer`), `tflite_backend`,
`input_layout` (`NHWC` etc.), `input_dtype`/`output_dtype`, `input_scale`,
`input_zero_point`, `output_scale`, `output_zero_point`, `relative_error`, and for
microcontrollers `header_path`, `flash_bytes`, `tensor_arena_bytes`, `fits_flash`
and `fits_ram`.

!!! warning "Channels-last input"
    TFLite models take image and audio input channels-last (`NHWC` / `NWC`), while
    PyTorch is channels-first. Check `result["input_layout"]` and feed your sensor
    data in that layout on the device.

### Check ops before converting

```python
from torchloop.edge import check_ops

report = check_ops(model, (1, 1, 49, 10), target="esp32")
for item in report["unsupported"]:
    print(item["onnx_op"], "in", item["module"], "-", item["reason"])
```

`deploy_to_edge` runs this check for microcontrollers and raises a `ValueError`
that names the PyTorch layers it can't convert. After conversion it warns if the
`.tflite` uses ops outside the TensorFlow Lite Micro int8 set (`CONV_2D`,
`DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, pooling, `RESHAPE`, `SOFTMAX`, `ADD`, `MUL`,
`MEAN`, `PAD`, `CONCATENATION`, `RELU`, `RELU6`, `LOGISTIC`, `TANH`, `QUANTIZE`,
`DEQUANTIZE`).

### Microcontroller firmware

For `esp32`, `deploy_to_edge` writes `kws.h` next to the model:

```c
alignas(16) const unsigned char g_model[] = { 0x1c, 0x00, ... };
const unsigned int g_model_len = 23456;
```

and returns `tensor_arena_bytes`, an estimate of the RAM TensorFlow Lite Micro needs.
You can also call the helpers directly:

```python
from torchloop.edge import to_c_array, estimate_tensor_arena

to_c_array("kws.tflite", "main/kws_model.h", var_name="g_model")
arena = estimate_tensor_arena("kws.tflite")
```

Using it from Arduino or ESP-IDF (TFLite Micro):

```cpp
#include "kws.h"   // written by torchloop
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

constexpr int kTensorArenaSize = 24 * 1024;   // result["tensor_arena_bytes"], rounded up
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

void setup() {
  const tflite::Model* model = tflite::GetModel(g_model);
  static tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddConv2D();
  resolver.AddFullyConnected();
  resolver.AddMean();
  resolver.AddReshape();
  resolver.AddSoftmax();
  resolver.AddQuantize();
  static tflite::MicroInterpreter interpreter(model, resolver, tensor_arena,
                                              kTensorArenaSize);
  interpreter.AllocateTensors();

  TfLiteTensor* input = interpreter.input(0);
  // quantize: q = x / input_scale + input_zero_point   (values from kws.json)
  // input->data.int8[i] = (int8_t)roundf(x[i] / 0.0123f) + (-3);
  interpreter.Invoke();
  // dequantize: y = (q - output_zero_point) * output_scale
}
```

The model card (`kws.json`) holds the shapes, layout, scales, zero points, class names
and normalization, so the firmware doesn't have to hardcode them.

### Check accuracy after quantization

```python
from torchloop import Evaluator

print(Evaluator(model).report(val_loader)["accuracy"])
print(Evaluator.from_tflite("kws.tflite").report(val_loader)["accuracy"])
```

---

## Complete Workflow Example

```python
import torch.nn as nn
from torchloop import Trainer, Evaluator
from torchloop.edge import estimate_model, deploy_to_edge

model = nn.Sequential(
    nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(),
    nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(),
    nn.Linear(16, 3),
)

trainer = Trainer(model, optimizer, criterion, device="cuda")
trainer.fit(train_loader, val_loader, epochs=30)

stats = estimate_model(model, (1, 1, 49, 10), target_device="esp32", dtype="int8")
assert stats["fits_flash"] and stats["fits_ram"]

result = deploy_to_edge(
    model, target="esp32", input_shape=(1, 1, 49, 10),
    output_path="kws.tflite", calibration_data=val_loader,
)
print(result["relative_error"], result["tensor_arena_bytes"], result["header_path"])
```

---

## Export Best Practices

!!! tip "Optimization Tips"
    1. **Use real calibration data**: 100–200 typical inputs from your validation set.
    2. **Check accuracy after quantization** with `Evaluator.from_tflite`.
    3. **Prefer standard layers**: Conv/Linear/ReLU/pooling convert and run everywhere;
       GELU, LayerNorm and attention may not run on TFLite Micro.
    4. **Batch size = 1** for microcontrollers.
    5. **Profile on the target device**: latency estimates are rough.

!!! warning "Common Issues"
    - **Unsupported operations**: run `check_ops` first.
    - **Dynamic shapes**: TFLite prefers fixed input shapes.
    - **Memory**: check `fits_flash` / `fits_ram` before flashing.

---

## API Reference

- [Exporter API](api/exporter.md)
