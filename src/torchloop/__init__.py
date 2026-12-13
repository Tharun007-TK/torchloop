"""
torchloop — Lightweight PyTorch utility library.

One install (``pip install torchloop``) brings everything. Import only what
your use case needs; nothing heavy is loaded until you use it:

    from torchloop import Trainer, Evaluator, Exporter         # train / eval / export
    from torchloop.edge import deploy_to_edge, estimate_model  # edge & MCU
    from torchloop.callbacks import WandBLogger, MLflowLogger  # logging

``import torchloop`` itself does not import torch, TensorFlow, ONNX,
matplotlib, scikit-learn, wandb or mlflow (PEP 562 lazy attributes).
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

__version__ = "0.4.1"
__author__ = "Tharun Kumar"

# public name -> module that defines it
_LAZY: dict[str, str] = {
    "Trainer": "torchloop.trainer",
    "Evaluator": "torchloop.evaluator",
    "Exporter": "torchloop.exporter",
    "Callback": "torchloop.callbacks.base",
    "WandBLogger": "torchloop.callbacks.wandb_logger",
    "MLflowLogger": "torchloop.callbacks.mlflow_logger",
    "deploy_to_edge": "torchloop.edge.deploy",
    "estimate_model": "torchloop.edge.estimate",
    "to_c_array": "torchloop.edge.firmware",
    "estimate_tensor_arena": "torchloop.edge.firmware",
    "check_ops": "torchloop.edge.ops",
    "doctor": "torchloop.cli",
}

__all__ = [
    "Trainer",
    "Evaluator",
    "Exporter",
    "Callback",
    "WandBLogger",
    "MLflowLogger",
    "deploy_to_edge",
    "estimate_model",
    "to_c_array",
    "estimate_tensor_arena",
    "check_ops",
    "doctor",
    "__version__",
]

if TYPE_CHECKING:  # real imports for IDEs and type checkers only
    from torchloop.callbacks.base import Callback
    from torchloop.callbacks.mlflow_logger import MLflowLogger
    from torchloop.callbacks.wandb_logger import WandBLogger
    from torchloop.cli import doctor
    from torchloop.edge.deploy import deploy_to_edge
    from torchloop.edge.estimate import estimate_model
    from torchloop.edge.firmware import estimate_tensor_arena, to_c_array
    from torchloop.edge.ops import check_ops
    from torchloop.evaluator import Evaluator
    from torchloop.exporter import Exporter
    from torchloop.trainer import Trainer


def __getattr__(name: str) -> Any:
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module 'torchloop' has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value  # cache: __getattr__ is not called again
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
