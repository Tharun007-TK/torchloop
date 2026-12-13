"""Weights & Biases callback integration for torchloop."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Optional

from torchloop.callbacks.base import Callback


class WandBLogger(Callback):
    """Log training metrics to Weights & Biases.

    Args:
        project: Weights & Biases project name.
        name: Optional run name.
        config: Optional run configuration dictionary.
    """

    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        config: Optional[dict[str, Any]] = None,
    ) -> None:
        self.project = project
        self.name = name
        self.config = config or {}
        try:
            self._wandb = import_module("wandb")
        except ImportError as exc:
            raise ImportError(
                "WandBLogger needs wandb: pip install wandb  "
                "(or pip install 'torchloop[logging]')"
            ) from exc

    def on_train_begin(self, logs: dict) -> None:
        """Initialize a W&B run."""
        wandb = self._wandb
        wandb.init(project=self.project, name=self.name, config=self.config)

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        """Log epoch metrics to W&B."""
        wandb = self._wandb
        wandb.log(logs, step=epoch)

    def on_train_end(self, logs: dict) -> None:
        """Finish the active W&B run."""
        wandb = self._wandb
        wandb.finish()
