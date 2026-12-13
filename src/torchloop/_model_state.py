"""Helpers that use a model without leaving it changed."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Optional, Union

import torch


def model_device(model: torch.nn.Module) -> torch.device:
    """Device of the model's first parameter (or buffer); CPU if it has none."""
    for param in model.parameters():
        return param.device
    for buffer in model.buffers():
        return buffer.device
    return torch.device("cpu")


@contextlib.contextmanager
def export_mode(
    model: torch.nn.Module,
    device: Optional[Union[str, torch.device]] = None,
) -> Iterator[torch.device]:
    """Put ``model`` in eval mode (and on ``device``) for the duration of a block.

    The model's ``training`` flag and device are restored afterwards, even if
    the block raises. Yields the device the model is on inside the block.
    """
    # per-module flags: a user may keep e.g. frozen BatchNorm layers in eval
    modes = [(m, m.training) for m in model.modules()]
    original = model_device(model)
    target = torch.device(device) if device is not None else original
    moved = target != original
    try:
        if moved:
            model.to(target)
        model.eval()
        yield target
    finally:
        for module, training in modes:
            module.training = training
        if moved:
            model.to(original)
