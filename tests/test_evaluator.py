import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torchloop import Evaluator


def _make_loader():
    X = torch.randn(64, 16)
    y = torch.randint(0, 3, (64,))
    return DataLoader(TensorDataset(X, y), batch_size=16)


def _make_model():
    return nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 3))


def test_report_returns_keys():
    model = _make_model()
    ev = Evaluator(model, device="cpu")
    result = ev.report(_make_loader(), class_names=["a", "b", "c"])
    assert "macro_f1" in result
    assert "per_class_f1" in result
    assert set(result["per_class_f1"].keys()) == {"a", "b", "c"}


def test_f1_per_class_length():
    model = _make_model()
    ev = Evaluator(model, device="cpu")
    scores = ev.f1_per_class(_make_loader())
    assert len(scores) == 3


def test_confusion_matrix_returns_figure():
    import matplotlib.pyplot as plt
    model = _make_model()
    ev = Evaluator(model, device="cpu")
    fig = ev.confusion_matrix(_make_loader())
    assert isinstance(fig, plt.Figure)
    plt.close(fig)

# ---------------------------------------------------------------------------
# Prompt 8: correctness fixes
# ---------------------------------------------------------------------------

import importlib.util  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402


class Fixed(nn.Module):
    """Returns preset logits for each sample index carried in x[:, 0]."""

    def __init__(self, logits):
        super().__init__()
        self.logits = torch.as_tensor(logits, dtype=torch.float32)
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return self.logits[x[:, 0].long()] + self.dummy * 0


def _loader_for(targets, batch=4):
    n = len(targets)
    X = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    return DataLoader(TensorDataset(X, torch.as_tensor(targets)), batch_size=batch)


def test_report_with_class_missing_from_data():
    # 3 class names, but class 2 never appears in data or predictions
    logits = [[5, 0, 0], [0, 5, 0], [5, 0, 0], [0, 5, 0]]
    ev = Evaluator(Fixed(logits), device="cpu")
    res = ev.report(_loader_for([0, 1, 0, 1]), class_names=["a", "b", "c"])
    assert set(res["per_class_f1"]) == {"a", "b", "c"}
    assert res["per_class_f1"]["c"] == 0.0
    fig = ev.confusion_matrix(_loader_for([0, 1, 0, 1]), class_names=["a", "b", "c"])
    import matplotlib.pyplot as plt

    plt.close(fig)
    assert len(ev.f1_per_class(_loader_for([0, 1, 0, 1]), ["a", "b", "c"])) == 3


def test_binary_single_logit_uses_sigmoid_threshold():
    logits = [[3.0], [-3.0], [0.4], [-0.4]]
    ev = Evaluator(Fixed(logits), device="cpu")
    res = ev.evaluate(_loader_for([1, 0, 1, 0]))
    assert res["preds"].tolist() == [1, 0, 1, 0]
    assert res["probs"].shape == (4, 2)
    assert ev.report(_loader_for([1, 0, 1, 0]))["macro_f1"] == 1.0
    strict = Evaluator(Fixed(logits), device="cpu", threshold=0.7)
    assert strict.evaluate(_loader_for([1, 0, 1, 0]))["preds"].tolist() == [1, 0, 0, 0]


def test_one_hot_targets_are_converted():
    logits = [[5, 0, 0], [0, 5, 0], [0, 0, 5]]
    ev = Evaluator(Fixed(logits), device="cpu")
    one_hot = torch.eye(3)
    res = ev.report(_loader_for(one_hot))
    assert res["accuracy"] == 1.0


def test_inference_is_cached_per_loader():
    calls = {"n": 0}

    class Counting(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 3)

        def forward(self, x):
            calls["n"] += 1
            return self.fc(x)

    ev = Evaluator(Counting(), device="cpu")
    loader = _make_loader()
    ev.report(loader)
    ev.f1_per_class(loader)
    import matplotlib.pyplot as plt

    plt.close(ev.confusion_matrix(loader))
    assert calls["n"] == 4  # one pass over 4 batches
    ev.clear_cache()
    ev.report(loader)
    assert calls["n"] == 8


def test_model_state_restored():
    model = _make_model().train()
    Evaluator(model, device="cpu").report(_make_loader())
    assert model.training is True


def test_roc_auc_and_top_k():
    logits = [[3, 1, 0], [0, 3, 1], [1, 0, 3], [0, 3, 1]]
    ev = Evaluator(Fixed(logits), device="cpu")
    loader = _loader_for([0, 1, 2, 0])
    assert ev.roc_auc(loader) is not None
    assert ev.top_k_accuracy(loader, k=1) == pytest.approx(0.75)
    assert ev.top_k_accuracy(loader, k=3) == 1.0
    res = ev.report(loader)
    assert res["roc_auc"] == pytest.approx(ev.roc_auc(loader))
    assert res["top_k_accuracy"] == pytest.approx(0.75)  # k = min(5, 3 - 1) = 2


def test_roc_auc_undefined_returns_none():
    ev = Evaluator(Fixed([[1.0], [2.0]]), device="cpu")
    assert ev.roc_auc(_loader_for([1, 1])) is None


_HAS_ORT = all(
    importlib.util.find_spec(m) for m in ("onnx", "onnxruntime", "onnxscript")
)


@pytest.mark.skipif(not _HAS_ORT, reason="onnx stack not installed")
def test_from_onnx_matches_torch(tmp_path):
    from torchloop import Exporter

    torch.manual_seed(0)
    model = _make_model()
    path = Exporter(model, (1, 16)).to_onnx(tmp_path / "m.onnx")
    loader = _make_loader()
    torch_res = Evaluator(model, device="cpu").report(loader)
    onnx_res = Evaluator.from_onnx(path).report(loader)
    assert onnx_res["accuracy"] == pytest.approx(torch_res["accuracy"])


_HAS_TFLITE = _HAS_ORT and importlib.util.find_spec("onnx2tf") is not None and (
    importlib.util.find_spec("ai_edge_litert") is not None
)


@pytest.mark.slow
@pytest.mark.skipif(not _HAS_TFLITE, reason="tflite stack not installed")
def test_from_tflite_int8_close_to_torch(tmp_path):
    import warnings

    from torchloop import Exporter

    torch.manual_seed(0)
    model = _make_model()
    X = torch.randn(200, 16)
    loader = DataLoader(TensorDataset(X, model(X).argmax(1).detach()), batch_size=32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        path = Exporter(model, (1, 16)).to_tflite(
            tmp_path / "m.tflite", quantize=True, calibration_data=loader
        )
    res = Evaluator.from_tflite(path).report(loader)
    assert res["accuracy"] > 0.9  # torch accuracy on its own labels is 1.0
    assert np.isfinite(res["macro_f1"])
