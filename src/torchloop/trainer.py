"""
torchloop.trainer
-----------------
Wraps the PyTorch training loop so you stop rewriting it.

Usage:
    from torchloop import Trainer
    import torch.optim.lr_scheduler as sched

    scheduler = sched.StepLR(optimizer, step_size=5, gamma=0.1)

    trainer = Trainer(
        model, optimizer, criterion,
        device="cuda",
        scheduler=scheduler,
        use_amp=True,
        patience=5,
    )
    trainer.fit(train_loader, val_loader, epochs=30)
    trainer.save("best.pt")
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any, Callable, Optional, Union

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm import tqdm

from torchloop.callbacks.base import Callback

_TARGET_KEYS = ("targets", "target", "labels", "label", "y")
_INPUT_KEYS = ("inputs", "input", "x")


class Trainer:
    """
    Minimal, opinionated PyTorch training loop.

    Args:
        model: nn.Module to train.
        optimizer: Any torch.optim optimizer.
        criterion: Loss function (nn.Module or callable).
        device: 'cuda', 'cuda:1', 'cpu', 'mps' or a torch.device.
            Auto-detects if None.
        metric_fn: Optional callable(preds, targets) -> float for val metric.
        patience: Early stopping patience (epochs). None = disabled.
        scheduler: Any torch.optim.lr_scheduler. Steps once per epoch.
            ReduceLROnPlateau is handled automatically.
        amp: Deprecated alias for use_amp, kept for backward compatibility.
        use_amp: Automatic mixed precision. float16 + GradScaler on CUDA; on
            CPU only with ``amp_dtype=torch.bfloat16``.
        amp_dtype: Autocast dtype. Default float16 on CUDA; pass
            torch.bfloat16 for CPU (or bf16 on CUDA, no GradScaler needed).
        accumulate_steps: Number of batches to accumulate gradients before an
            optimizer step.
        clip_grad_norm: If set, clip the gradient norm to this value before
            each optimizer step.
        callbacks: Optional list of callback instances.

    Set ``trainer.stop_training = True`` (e.g. from a callback through
    ``self.trainer``) to stop after the current epoch.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: Callable,
        device: Optional[Union[str, torch.device]] = None,
        metric_fn: Optional[Callable] = None,
        patience: Optional[int] = None,
        scheduler: Optional[object] = None,
        amp: Optional[bool] = None,
        use_amp: bool = False,
        accumulate_steps: int = 1,
        callbacks: Optional[list[Callback]] = None,
        clip_grad_norm: Optional[float] = None,
        amp_dtype: Optional[torch.dtype] = None,
    ):
        if accumulate_steps < 1:
            raise ValueError("accumulate_steps must be >= 1")

        if amp is not None:
            warnings.warn(
                "`amp` is deprecated and will be removed in a future release; "
                "use `use_amp` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            use_amp = amp

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.metric_fn = metric_fn
        self.patience = patience
        self.scheduler = scheduler
        self.accumulate_steps = accumulate_steps
        self.clip_grad_norm = clip_grad_norm
        self.callbacks = list(callbacks) if callbacks is not None else []
        self.stop_training = False

        is_cuda = self.device.type == "cuda"
        cpu_bf16 = self.device.type == "cpu" and amp_dtype == torch.bfloat16
        if use_amp and not (is_cuda or cpu_bf16):
            warnings.warn(
                "AMP requested on non-CUDA device. AMP will be disabled "
                "(pass amp_dtype=torch.bfloat16 for CPU autocast).",
                UserWarning,
                stacklevel=2,
            )
        self.use_amp = bool(use_amp and (is_cuda or cpu_bf16))
        self.amp = self.use_amp
        self.amp_dtype = amp_dtype or (torch.float16 if is_cuda else torch.bfloat16)
        needs_scaler = self.use_amp and is_cuda and self.amp_dtype == torch.float16
        self.scaler = torch.amp.GradScaler("cuda") if needs_scaler else None

        self.history: dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "val_metric": [],
            "lr": [],
        }
        self.epoch = 0
        self._best_val_loss = float("inf")
        self._best_state: Optional[dict] = None
        self._no_improve_count = 0

    # Backward compatibility: _stop_early used to be the (never set) flag.
    @property
    def _stop_early(self) -> bool:
        return self.stop_training

    @_stop_early.setter
    def _stop_early(self, value: bool) -> None:
        self.stop_training = value

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 10,
        resume_from: Optional[Union[str, Path]] = None,
    ) -> dict[str, list[Any]]:
        """
        Train the model up to ``epochs`` total epochs.

        Args:
            resume_from: A checkpoint written by :meth:`save_checkpoint`; training
                continues from the epoch after the saved one.

        Returns:
            history dict with train_loss, val_loss, val_metric, lr per epoch.
        """
        start = 1
        if resume_from is not None:
            self.load_checkpoint(resume_from)
            start = self.epoch + 1
        self.stop_training = False
        for callback in self.callbacks:
            setter = getattr(callback, "set_trainer", None)
            if setter is not None:
                setter(self)
            else:
                callback.trainer = self  # type: ignore[attr-defined]

        self._run_callbacks("on_train_begin", dict(self.history))
        try:
            for epoch in range(start, epochs + 1):
                self.epoch = epoch
                self._run_callbacks("on_epoch_begin", {"epoch": epoch})
                t0 = time.time()
                train_loss = self._train_epoch(train_loader)
                self.history["train_loss"].append(train_loss)

                val_loss, val_metric = None, None
                if val_loader is not None:
                    val_loss, val_metric = self._val_epoch(val_loader)
                    self.history["val_loss"].append(val_loss)
                    self.history["val_metric"].append(val_metric)
                    self._checkpoint(val_loss)

                self._step_scheduler(val_loss)
                current_lr = self._current_lr()
                self.history["lr"].append(current_lr)

                self._log(
                    epoch, epochs, train_loss, val_loss,
                    val_metric, current_lr, time.time() - t0,
                )

                epoch_logs = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_metric": val_metric,
                    "lr": current_lr,
                }
                self._run_callbacks("on_epoch_end", epoch_logs)

                if self._should_stop():
                    print(f"  Early stopping triggered at epoch {epoch}.")
                    break

            if self._best_state is not None:
                self.model.load_state_dict(self._best_state)
                print("  Restored best model weights.")
        finally:
            # also on errors / Ctrl+C, so MLflow / W&B runs get closed
            self._run_callbacks("on_train_end", dict(self.history))
        return self.history

    def add_callback(self, callback: Callback) -> None:
        """Add a callback instance to the trainer."""
        self.callbacks.append(callback)

    def save(self, path: str | Path) -> None:
        """Save model state dict to path."""
        torch.save(self.model.state_dict(), path)
        print(f"  Saved → {path}")

    def load(self, path: str | Path) -> None:
        """Load model state dict from path (weights only, no pickled code)."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        if isinstance(state, dict) and "model" in state and "epoch" in state:
            state = state["model"]  # a full checkpoint
        self.model.load_state_dict(state)
        print(f"  Loaded ← {path}")

    def save_checkpoint(self, path: str | Path) -> None:
        """Save everything needed to resume: model, optimizer, scheduler,
        AMP scaler, epoch, history and early-stopping state."""
        state = {
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": (
                self.scheduler.state_dict()  # type: ignore[attr-defined]
                if self.scheduler is not None
                else None
            ),
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "epoch": self.epoch,
            "history": self.history,
            "best_val_loss": self._best_val_loss,
            "best_state": self._best_state,
            "no_improve_count": self._no_improve_count,
        }
        torch.save(state, path)
        print(f"  Checkpoint saved → {path} (epoch {self.epoch})")

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore a checkpoint written by :meth:`save_checkpoint`."""
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self.scheduler is not None and state.get("scheduler") is not None:
            self.scheduler.load_state_dict(state["scheduler"])  # type: ignore[attr-defined]
        if self.scaler is not None and state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])
        self.epoch = int(state["epoch"])
        self.history = state["history"]
        self._best_val_loss = float(state["best_val_loss"])
        self._best_state = state.get("best_state")
        self._no_improve_count = int(state["no_improve_count"])
        print(f"  Resumed ← {path} (epoch {self.epoch})")

    # ------------------------------------------------------------------
    # Batches (override _unpack_batch for custom batch formats)
    # ------------------------------------------------------------------

    def _unpack_batch(self, batch: Any) -> tuple[Any, Any]:
        """Split a batch into ``(inputs, targets)``.

        Supports ``(inputs, targets)``, ``(inputs, targets, *extra)`` and dicts
        with a target key (``targets``/``target``/``labels``/``label``/``y``)
        plus either an input key (``inputs``/``input``/``x``) or the remaining
        keys, which are passed to the model as keyword arguments.
        """
        if isinstance(batch, dict):
            target_key = next((k for k in _TARGET_KEYS if k in batch), None)
            if target_key is None:
                raise ValueError(
                    "dict batch needs a target key: one of " + ", ".join(_TARGET_KEYS)
                )
            input_key = next((k for k in _INPUT_KEYS if k in batch), None)
            if input_key is not None:
                return batch[input_key], batch[target_key]
            return {k: v for k, v in batch.items() if k != target_key}, batch[
                target_key
            ]
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            return batch[0], batch[1]
        raise ValueError(
            "batch must be (inputs, targets[, ...]) or a dict; override "
            "Trainer._unpack_batch for other formats"
        )

    def _forward(self, inputs: Any) -> Any:
        if isinstance(inputs, dict):
            return self.model(**inputs)
        return self.model(inputs)

    def _to_device(self, obj: Any) -> Any:
        if isinstance(obj, torch.Tensor):
            return obj.to(self.device, non_blocking=True)
        if isinstance(obj, dict):
            return {k: self._to_device(v) for k, v in obj.items()}
        if isinstance(obj, (tuple, list)):
            return type(obj)(self._to_device(v) for v in obj)
        return obj

    @staticmethod
    def _batch_size(obj: Any) -> int:
        if isinstance(obj, torch.Tensor):
            return int(obj.shape[0]) if obj.dim() > 0 else 1
        if isinstance(obj, dict):
            return Trainer._batch_size(next(iter(obj.values())))
        if isinstance(obj, (tuple, list)) and obj:
            return Trainer._batch_size(obj[0])
        return 1

    def _autocast(self) -> Any:
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        seen = 0
        self.optimizer.zero_grad(set_to_none=True)

        pending_steps = 0
        for batch_idx, batch in enumerate(tqdm(loader, desc="  train", leave=False)):
            inputs, targets = self._unpack_batch(batch)
            inputs, targets = self._to_device(inputs), self._to_device(targets)

            with self._autocast():
                outputs = self._forward(inputs)
                raw_loss = self.criterion(outputs, targets)
                loss = raw_loss / self.accumulate_steps
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            pending_steps += 1
            if pending_steps == self.accumulate_steps:
                self._optimizer_step()
                pending_steps = 0

            batch_size = self._batch_size(targets)
            total_loss += raw_loss.item() * batch_size
            seen += batch_size
            self._run_callbacks(
                "on_batch_end", {"batch": batch_idx, "loss": raw_loss.item()}
            )

        if pending_steps > 0:
            # The last window had fewer batches than accumulate_steps but each
            # loss was divided by accumulate_steps: rescale to a true mean.
            self._scale_grads(self.accumulate_steps / pending_steps)
            self._optimizer_step()

        return total_loss / max(seen, 1)

    def _scale_grads(self, factor: float) -> None:
        if factor == 1.0:
            return
        for group in self.optimizer.param_groups:
            for param in group["params"]:
                if param.grad is not None:
                    param.grad.mul_(factor)

    def _optimizer_step(self) -> None:
        if self.scaler is not None:
            if self.clip_grad_norm is not None:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def _val_epoch(self, loader: DataLoader) -> tuple[float, Optional[float]]:
        self.model.eval()
        total_loss = 0.0
        seen = 0
        all_preds, all_targets = [], []
        with torch.no_grad():
            for batch in tqdm(loader, desc="  val  ", leave=False):
                inputs, targets = self._unpack_batch(batch)
                inputs, targets = self._to_device(inputs), self._to_device(targets)
                with self._autocast():
                    outputs = self._forward(inputs)
                    loss = self.criterion(outputs, targets)
                batch_size = self._batch_size(targets)
                total_loss += loss.item() * batch_size
                seen += batch_size
                if self.metric_fn is not None:
                    all_preds.append(outputs.float().cpu())
                    all_targets.append(targets.cpu())
        avg_loss = total_loss / max(seen, 1)
        metric = None
        if self.metric_fn is not None and all_preds:
            metric = self.metric_fn(
                torch.cat(all_preds), torch.cat(all_targets)
            )
        return avg_loss, metric

    def _checkpoint(self, val_loss: float) -> None:
        if val_loss < self._best_val_loss:
            self._best_val_loss = val_loss
            self._best_state = {
                k: v.clone() for k, v in self.model.state_dict().items()
            }
            self._no_improve_count = 0
        else:
            self._no_improve_count += 1

    def _step_scheduler(self, val_loss: Optional[float]) -> None:
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, ReduceLROnPlateau):
            if val_loss is not None:
                self.scheduler.step(val_loss)
        else:
            self.scheduler.step()  # type: ignore[attr-defined]

    def _current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def _should_stop(self) -> bool:
        return (
            self.stop_training
            or (
                self.patience is not None
                and self._no_improve_count >= self.patience
            )
        )

    def _run_callbacks(self, event: str, logs: dict[str, Any]) -> None:
        for callback in (self.callbacks or []):
            hook = getattr(callback, event, None)
            if hook is None:
                continue
            if event in {"on_epoch_end", "on_epoch_begin"}:
                hook(int(logs.get("epoch", 0)), logs)
            elif event == "on_batch_end":
                hook(int(logs.get("batch", 0)), logs)
            else:
                hook(logs)

    @staticmethod
    def _log(
        epoch, epochs, train_loss, val_loss,
        val_metric, lr, elapsed,
    ) -> None:
        parts = [
            f"Epoch [{epoch:>3}/{epochs}]",
            f"train_loss={train_loss:.4f}",
        ]
        if val_loss is not None:
            parts.append(f"val_loss={val_loss:.4f}")
        if val_metric is not None:
            parts.append(f"val_metric={val_metric:.4f}")
        parts.append(f"lr={lr:.2e}")
        parts.append(f"({elapsed:.1f}s)")
        print("  " + "  ".join(parts))
