# Edge

Deployment to ONNX, TFLite (including full-int8 for microcontrollers) and CoreML,
plus firmware helpers, op checks and resource estimates.

```python
from torchloop.edge import deploy_to_edge, estimate_model, check_ops, to_c_array
```

## Deploy

::: torchloop.edge.deploy.deploy_to_edge

## Estimate

::: torchloop.edge.estimate.estimate_model

## Firmware

::: torchloop.edge.firmware.to_c_array

::: torchloop.edge.firmware.estimate_tensor_arena

::: torchloop.edge.firmware.check_device_budget

## Op compatibility

::: torchloop.edge.ops.check_ops

::: torchloop.edge.ops.check_tflm_ops

## TFLite pipeline

::: torchloop.edge.tflite.convert_onnx_to_tflite

::: torchloop.edge.tflite.calibration_array

::: torchloop.edge.tflite.describe_tflite

## Diagnostics

::: torchloop.cli.doctor
