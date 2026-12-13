# Callbacks

Hooks that run during `Trainer.fit()`. Subclass `Callback` and override the hooks
you need; `self.trainer` gives access to the trainer, for example to stop training
with `self.trainer.stop_training = True`.

```python
from torchloop.callbacks import Callback, MLflowLogger, WandBLogger
```

::: torchloop.callbacks.base.Callback

::: torchloop.callbacks.wandb_logger.WandBLogger

::: torchloop.callbacks.mlflow_logger.MLflowLogger
