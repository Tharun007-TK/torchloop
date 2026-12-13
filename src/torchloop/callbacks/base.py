"""Base callback abstractions for torchloop training events."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from torchloop.trainer import Trainer


class Callback:
    """Base callback with optional training lifecycle hooks.

    Subclasses can override any hook they need. ``self.trainer`` is set by the
    Trainer before training starts, so a callback can stop training with
    ``self.trainer.stop_training = True``.
    """

    trainer: Optional["Trainer"] = None

    def set_trainer(self, trainer: "Trainer") -> None:
        """Called by the Trainer before ``on_train_begin``."""
        self.trainer = trainer

    def on_train_begin(self, logs: dict) -> None:
        """Run before training starts."""

    def on_epoch_begin(self, epoch: int, logs: dict) -> None:
        """Run at the start of each epoch."""

    def on_batch_end(self, batch: int, logs: dict) -> None:
        """Run after each training batch (``logs`` has ``loss``)."""

    def on_epoch_end(self, epoch: int, logs: dict) -> None:
        """Run at the end of each epoch."""

    def on_train_end(self, logs: dict) -> None:
        """Run after training finishes, also when it fails or is interrupted."""
