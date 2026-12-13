import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchloop import Trainer
from torchloop.callbacks import Callback


def _make_loader(n=64, features=16, classes=3, batch=16):
    X = torch.randn(n, features)
    y = torch.randint(0, classes, (n,))
    return DataLoader(TensorDataset(X, y), batch_size=batch)


def _make_model(features=16, classes=3):
    return nn.Sequential(nn.Linear(features, 32), nn.ReLU(), nn.Linear(32, classes))


def test_trainer_fit_returns_history():
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(model, optimizer, criterion, device="cpu")
    history = trainer.fit(_make_loader(), _make_loader(), epochs=3)
    assert "train_loss" in history
    assert len(history["train_loss"]) == 3


def test_trainer_early_stopping():
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(model, optimizer, criterion, device="cpu", patience=2)
    history = trainer.fit(_make_loader(), _make_loader(), epochs=20)
    assert len(history["train_loss"]) <= 20


def test_trainer_save_load(tmp_path):
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(model, optimizer, criterion, device="cpu")
    trainer.fit(_make_loader(), epochs=1)
    save_path = tmp_path / "model.pt"
    trainer.save(save_path)
    assert save_path.exists()
    trainer.load(save_path)

def test_trainer_with_metric_fn():
    from sklearn.metrics import f1_score as skf1

    def metric_fn(preds, targets):
        p = preds.argmax(dim=1).numpy()
        t = targets.numpy()
        return skf1(t, p, average="macro", zero_division=0)

    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(model, optimizer, criterion, device="cpu", metric_fn=metric_fn)
    history = trainer.fit(_make_loader(), _make_loader(), epochs=2)
    assert "val_metric" in history
    assert len(history["val_metric"]) == 2

def test_trainer_with_scheduler():
    import torch.optim.lr_scheduler as sched
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    scheduler = sched.StepLR(optimizer, step_size=1, gamma=0.5)
    trainer = Trainer(
        model, optimizer, criterion, device="cpu", scheduler=scheduler
    )
    history = trainer.fit(_make_loader(), _make_loader(), epochs=3)
    assert history["lr"][2] < history["lr"][0]


def test_trainer_with_plateau_scheduler():
    import torch.optim.lr_scheduler as sched
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    scheduler = sched.ReduceLROnPlateau(optimizer, patience=1)
    trainer = Trainer(
        model, optimizer, criterion, device="cpu", scheduler=scheduler
    )
    history = trainer.fit(_make_loader(), _make_loader(), epochs=3)
    assert "lr" in history
    assert len(history["lr"]) == 3


def test_use_amp_silently_disabled_on_cpu():
    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(
        model, optimizer, criterion, device="cpu", use_amp=True
    )
    assert trainer.amp is False
    history = trainer.fit(_make_loader(), epochs=2)
    assert len(history["train_loss"]) == 2


def test_trainer_gradient_accumulation():
    model = _make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(
        model,
        optimizer,
        criterion,
        device="cpu",
        accumulate_steps=3,
    )

    step_count = 0
    original_step = optimizer.step

    def _counting_step(*args, **kwargs):
        nonlocal step_count
        step_count += 1
        return original_step(*args, **kwargs)

    optimizer.step = _counting_step  # type: ignore[assignment]
    trainer.fit(_make_loader(n=64, batch=16), epochs=1)

    assert step_count == 2


def test_trainer_invalid_accumulate_steps_raises():
    model = _make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    criterion = nn.CrossEntropyLoss()
    with pytest.raises(ValueError, match="accumulate_steps must be >= 1"):
        Trainer(model, optimizer, criterion, accumulate_steps=0)


def test_trainer_callbacks_triggered():
    class Recorder(Callback):
        def __init__(self):
            self.train_begin = 0
            self.epoch_end = 0
            self.train_end = 0

        def on_train_begin(self, logs=None):
            self.train_begin += 1

        def on_epoch_end(self, epoch, logs=None):
            self.epoch_end += 1

        def on_train_end(self, logs=None):
            self.train_end += 1

    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    recorder = Recorder()

    trainer = Trainer(
        model,
        optimizer,
        criterion,
        device="cpu",
        callbacks=[recorder],
    )
    trainer.fit(_make_loader(n=32, batch=8), epochs=2)

    assert recorder.train_begin == 1
    assert recorder.epoch_end == 2
    assert recorder.train_end == 1


def test_callback_receives_epoch_end_for_each_epoch():
    class EpochRecorder(Callback):
        def __init__(self):
            self.epochs = []

        def on_epoch_end(self, epoch, logs=None):
            self.epochs.append(epoch)

    model = _make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    callback = EpochRecorder()

    trainer = Trainer(
        model,
        optimizer,
        criterion,
        device="cpu",
        callbacks=[callback],
    )
    trainer.fit(_make_loader(), _make_loader(), epochs=3)
    assert callback.epochs == [1, 2, 3]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_trainer_amp_cuda():
    model = _make_model().cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    trainer = Trainer(
        model,
        optimizer,
        criterion,
        device="cuda",
        use_amp=True,
    )
    history = trainer.fit(_make_loader(), epochs=1)
    assert trainer.use_amp is True
    assert len(history["train_loss"]) == 1

# ---------------------------------------------------------------------------
# Prompt 7: correctness fixes
# ---------------------------------------------------------------------------


def _const_loss_setup():
    """Model whose per-sample loss equals the target value (easy to check)."""

    class Zero(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return self.w * 0 + x.sum(dim=1) * 0

    def criterion(out, y):
        return (out + y).mean()

    return Zero(), criterion


def test_average_loss_uses_samples_seen_with_drop_last():
    model, criterion = _const_loss_setup()
    X = torch.zeros(10, 2)
    y = torch.tensor([1.0] * 8 + [100.0] * 2)
    loader = DataLoader(TensorDataset(X, y), batch_size=4, drop_last=True)
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.0), criterion,
                      device="cpu")
    assert trainer._train_epoch(loader) == pytest.approx(1.0)
    val_loss, _ = trainer._val_epoch(loader)
    assert val_loss == pytest.approx(1.0)


def test_average_loss_with_subset_sampler():
    from torch.utils.data import SubsetRandomSampler

    model, criterion = _const_loss_setup()
    X = torch.zeros(10, 2)
    y = torch.tensor([2.0] * 5 + [50.0] * 5)
    loader = DataLoader(TensorDataset(X, y), batch_size=2,
                        sampler=SubsetRandomSampler(list(range(5))))
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.0), criterion,
                      device="cpu")
    assert trainer._train_epoch(loader) == pytest.approx(2.0)


def test_device_is_normalised_and_cuda_index_enables_amp(monkeypatch):
    model = _make_model()
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.1),
                      nn.CrossEntropyLoss(), device=torch.device("cpu"))
    assert trainer.device == torch.device("cpu")
    if torch.cuda.is_available():
        t = Trainer(_make_model(), torch.optim.SGD(model.parameters(), lr=0.1),
                    nn.CrossEntropyLoss(), device="cuda:0", use_amp=True)
        assert t.use_amp is True and t.scaler is not None


def test_cpu_bf16_autocast():
    model = _make_model()
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.1),
                      nn.CrossEntropyLoss(), device="cpu", use_amp=True,
                      amp_dtype=torch.bfloat16)
    assert trainer.use_amp is True
    assert trainer.scaler is None
    history = trainer.fit(_make_loader(), epochs=1)
    assert len(history["train_loss"]) == 1


def test_partial_accumulation_window_is_a_true_mean():
    """5 batches, accumulate 4: the last 1-batch step must not be 4x too small."""
    torch.manual_seed(0)
    X = torch.randn(5, 3)
    y = torch.randn(5, 1)
    loader = DataLoader(TensorDataset(X, y), batch_size=1)

    model = nn.Linear(3, 1)
    ref = nn.Linear(3, 1)
    ref.load_state_dict(model.state_dict())
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.1),
                      nn.MSELoss(), device="cpu", accumulate_steps=4)
    trainer._train_epoch(loader)

    opt = torch.optim.SGD(ref.parameters(), lr=0.1)
    for idx in ([0, 1, 2, 3], [4]):
        opt.zero_grad()
        loss = sum(nn.functional.mse_loss(ref(X[i:i + 1]), y[i:i + 1]) for i in idx)
        (loss / len(idx)).backward()
        opt.step()
    for a, b in zip(model.parameters(), ref.parameters()):
        assert torch.allclose(a, b, atol=1e-6)


def test_callback_can_stop_training():
    class StopAt2(Callback):
        def on_epoch_end(self, epoch, logs):
            if epoch == 2:
                self.trainer.stop_training = True

    model = _make_model()
    trainer = Trainer(model, torch.optim.Adam(model.parameters()),
                      nn.CrossEntropyLoss(), device="cpu", callbacks=[StopAt2()])
    history = trainer.fit(_make_loader(), epochs=10)
    assert len(history["train_loss"]) == 2


def test_new_callback_hooks_called():
    class Rec(Callback):
        def __init__(self):
            self.begins, self.batches = [], 0

        def on_epoch_begin(self, epoch, logs):
            self.begins.append(epoch)

        def on_batch_end(self, batch, logs):
            assert "loss" in logs
            self.batches += 1

    rec = Rec()
    model = _make_model()
    Trainer(model, torch.optim.Adam(model.parameters()), nn.CrossEntropyLoss(),
            device="cpu", callbacks=[rec]).fit(_make_loader(n=64, batch=16), epochs=2)
    assert rec.begins == [1, 2]
    assert rec.batches == 8


def test_on_train_end_runs_when_training_fails():
    class Rec(Callback):
        ended = False

        def on_train_end(self, logs):
            Rec.ended = True

    def bad_criterion(out, y):
        raise KeyboardInterrupt

    model = _make_model()
    trainer = Trainer(model, torch.optim.Adam(model.parameters()), bad_criterion,
                      device="cpu", callbacks=[Rec()])
    with pytest.raises(KeyboardInterrupt):
        trainer.fit(_make_loader(), epochs=1)
    assert Rec.ended is True


def test_load_uses_weights_only(tmp_path, monkeypatch):
    model = _make_model()
    trainer = Trainer(model, torch.optim.Adam(model.parameters()),
                      nn.CrossEntropyLoss(), device="cpu")
    path = tmp_path / "m.pt"
    trainer.save(path)
    seen = {}
    real_load = torch.load

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy)
    trainer.load(path)
    assert seen["weights_only"] is True


def test_plateau_subclass_detected_with_isinstance():
    import torch.optim.lr_scheduler as sched

    class MyPlateau(sched.ReduceLROnPlateau):
        pass

    model = _make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
    scheduler = MyPlateau(optimizer, patience=0, factor=0.5)
    trainer = Trainer(model, optimizer, nn.CrossEntropyLoss(), device="cpu",
                      scheduler=scheduler)
    trainer._step_scheduler(1.0)
    trainer._step_scheduler(2.0)  # no improvement -> lr halves
    assert optimizer.param_groups[0]["lr"] == 0.5


def test_dict_and_extra_tuple_batches():
    class DictDS(torch.utils.data.Dataset):
        def __len__(self):
            return 16

        def __getitem__(self, i):
            return {"x": torch.randn(16), "label": torch.tensor(i % 3)}

    model = _make_model()
    trainer = Trainer(model, torch.optim.Adam(model.parameters()),
                      nn.CrossEntropyLoss(), device="cpu")
    history = trainer.fit(DataLoader(DictDS(), batch_size=4), epochs=1)
    assert len(history["train_loss"]) == 1

    triples = DataLoader(
        TensorDataset(torch.randn(16, 16), torch.randint(0, 3, (16,)), torch.ones(16)),
        batch_size=4,
    )
    assert len(trainer.fit(triples, epochs=1)["train_loss"]) == 2  # history accumulates


def test_clip_grad_norm(monkeypatch):
    calls = []
    real = nn.utils.clip_grad_norm_

    def spy(params, max_norm, *a, **k):
        calls.append(max_norm)
        return real(params, max_norm, *a, **k)

    monkeypatch.setattr(nn.utils, "clip_grad_norm_", spy)
    model = _make_model()
    trainer = Trainer(model, torch.optim.SGD(model.parameters(), lr=0.1),
                      nn.CrossEntropyLoss(), device="cpu", clip_grad_norm=1.0)
    trainer.fit(_make_loader(n=32, batch=16), epochs=1)
    assert calls == [1.0, 1.0]


def test_checkpoint_resume(tmp_path):
    import torch.optim.lr_scheduler as sched

    torch.manual_seed(0)
    model = _make_model()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scheduler = sched.StepLR(optimizer, step_size=1, gamma=0.5)
    trainer = Trainer(model, optimizer, nn.CrossEntropyLoss(), device="cpu",
                      scheduler=scheduler)
    trainer.fit(_make_loader(), _make_loader(), epochs=2)
    ckpt = tmp_path / "ckpt.pt"
    trainer.save_checkpoint(ckpt)

    model2 = _make_model()
    optimizer2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    scheduler2 = sched.StepLR(optimizer2, step_size=1, gamma=0.5)
    trainer2 = Trainer(model2, optimizer2, nn.CrossEntropyLoss(), device="cpu",
                       scheduler=scheduler2)
    history = trainer2.fit(_make_loader(), _make_loader(), epochs=4, resume_from=ckpt)

    assert len(history["train_loss"]) == 4  # 2 restored + 2 new
    assert trainer2.epoch == 4
    assert history["lr"][2] == pytest.approx(0.1 * 0.5 ** 3)
