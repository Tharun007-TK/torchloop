"""Tests for torchloop callback integrations."""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchloop import Trainer
from torchloop.callbacks import Callback, MLflowLogger, WandBLogger


def _make_loader(n: int = 32, features: int = 8, classes: int = 3) -> DataLoader:
    x_data = torch.randn(n, features)
    y_data = torch.randint(0, classes, (n,))
    dataset = TensorDataset(x_data, y_data)
    return DataLoader(dataset, batch_size=8)


def _make_model(features: int = 8, classes: int = 3) -> nn.Module:
    return nn.Sequential(nn.Linear(features, 16), nn.ReLU(), nn.Linear(16, classes))


def test_callback_base_methods_are_noop() -> None:
    """Ensure base callback methods are safe no-op defaults."""
    callback = Callback()
    callback.on_train_begin({"start": True})
    callback.on_epoch_end(1, {"loss": 1.0})
    callback.on_train_end({"done": True})


def test_wandb_logger_raises_if_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise ImportError when wandb is unavailable at runtime."""
    monkeypatch.setitem(sys.modules, "wandb", None)
    with pytest.raises(ImportError, match=r"WandBLogger needs wandb: pip install"):
        WandBLogger(project="proj")



def test_mlflow_logger_raises_if_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Raise ImportError when mlflow is unavailable at runtime."""
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match=r"torchloop\[logging\]"):
        MLflowLogger(experiment_name="exp")



def test_trainer_accepts_empty_callbacks_list() -> None:
    """Allow explicit empty callback lists during fit execution."""
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device="cpu",
        callbacks=[],
    )

    history = trainer.fit(_make_loader(), _make_loader(), epochs=2)
    assert len(history["train_loss"]) == 2



def test_trainer_calls_on_epoch_end() -> None:
    """Invoke callback epoch-end hook once per epoch with epoch indices."""

    class TestCallback(Callback):
        def __init__(self) -> None:
            self.epochs: list[int] = []

        def on_epoch_end(self, epoch: int, logs: dict) -> None:
            self.epochs.append(epoch)

    callback = TestCallback()
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device="cpu",
        callbacks=[callback],
    )
    trainer.fit(_make_loader(), _make_loader(), epochs=3)

    assert callback.epochs == [1, 2, 3]


def test_loggers_import_library_once_and_use_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The library is imported in __init__ and reused by every hook."""
    import types

    calls: list[str] = []
    fake_mlflow = types.SimpleNamespace(
        set_tracking_uri=lambda uri: calls.append(f"uri:{uri}"),
        set_experiment=lambda name: calls.append(f"exp:{name}"),
        start_run=lambda run_name=None: calls.append("start"),
        log_metrics=lambda metrics, step: calls.append(f"log:{step}"),
        end_run=lambda: calls.append("end"),
    )
    fake_wandb = types.SimpleNamespace(
        init=lambda **kw: calls.append("w-init"),
        log=lambda logs, step: calls.append(f"w-log:{step}"),
        finish=lambda: calls.append("w-finish"),
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    loggers = [MLflowLogger("exp", tracking_uri="file:x"), WandBLogger("proj")]
    monkeypatch.delitem(sys.modules, "mlflow")  # hooks must not re-import
    monkeypatch.delitem(sys.modules, "wandb")

    model = _make_model()
    Trainer(model, torch.optim.Adam(model.parameters()), nn.CrossEntropyLoss(),
            device="cpu", callbacks=loggers).fit(_make_loader(), epochs=1)
    assert calls == ["uri:file:x", "exp:exp", "start", "w-init", "log:1",
                     "w-log:1", "end", "w-finish"]
