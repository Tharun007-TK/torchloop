"""
torchloop.evaluator
-------------------
One-call classification diagnostics. No more assembling sklearn +
matplotlib calls manually across every project.

Usage:
    from torchloop import Evaluator

    ev = Evaluator(model, device="cuda")
    ev.report(val_loader, class_names=["cat", "dog"])
    ev.confusion_matrix(val_loader)

    # the same metrics on the exported model, to see the quantization drop
    Evaluator.from_tflite("model.tflite").report(val_loader)
"""
# pyright: reportMissingImports=false

from __future__ import annotations

import contextlib
import warnings
import weakref
from importlib import import_module
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    top_k_accuracy_score,
)
from torch.utils.data import DataLoader

from torchloop._model_state import export_mode

Predictor = Callable[[torch.Tensor], np.ndarray]


class Evaluator:
    """
    Classification model evaluator.

    Args:
        model: Trained nn.Module. It is not modified: its training flag
                and device are restored after each evaluation.
        device: 'cuda', 'cpu', or 'mps'. Auto-detects if None.
        threshold: Decision threshold for single-logit binary models.
        num_classes: Number of classes, so metrics stay well-defined when a
                class is missing from the data (``class_names`` also
                sets it).
        cache: Reuse inference results for the same loader, so
                ``report`` then ``confusion_matrix`` runs inference once.
                Call :meth:`clear_cache` if the loader's data changes.
    """

    def __init__(
        self,
        model: Optional[nn.Module],
        device: Optional[str] = None,
        threshold: float = 0.5,
        num_classes: Optional[int] = None,
        cache: bool = True,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model
        self.threshold = threshold
        self.num_classes = num_classes
        self.cache = cache
        self._cache: weakref.WeakKeyDictionary[Any, dict[str, np.ndarray]] = (
            weakref.WeakKeyDictionary()
        )
        self._predictor: Optional[Predictor] = None

    # ------------------------------------------------------------------
    # Exported models
    # ------------------------------------------------------------------

    @classmethod
    def from_tflite(cls, path: str | Path, **kwargs: Any) -> "Evaluator":
        """Evaluate a ``.tflite`` file (int8 quantize/dequantize and the
        channels-last layout are handled). Batches use PyTorch layout."""
        from torchloop.edge.tflite import _layout_for, load_interpreter, run_tflite

        interp = load_interpreter(path)
        in_shape = tuple(int(d) for d in interp.get_input_details()[0]["shape"])
        ev = cls(None, device="cpu", **kwargs)

        def predict(inputs: torch.Tensor) -> np.ndarray:
            x = inputs.detach().cpu().float().numpy()
            step = in_shape[0] or 1
            layout = _layout_for((step, *x.shape[1:]), in_shape)
            outs = []
            for start in range(0, len(x), step):
                chunk = x[start:start + step]
                n = len(chunk)
                if n < step:
                    chunk = np.concatenate([chunk, np.repeat(chunk[-1:], step - n, 0)])
                outs.append(run_tflite(interp, chunk, layout)[:n])
            return np.concatenate(outs).reshape(len(x), -1)

        ev._predictor = predict
        return ev

    @classmethod
    def from_onnx(cls, path: str | Path, **kwargs: Any) -> "Evaluator":
        """Evaluate an ``.onnx`` file with onnxruntime."""
        ort = import_module("onnxruntime")
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        meta = session.get_inputs()[0]
        static_batch = meta.shape[0] if isinstance(meta.shape[0], int) else None
        ev = cls(None, device="cpu", **kwargs)

        def predict(inputs: torch.Tensor) -> np.ndarray:
            x = inputs.detach().cpu().float().numpy()
            step = static_batch or len(x)
            outs = []
            for start in range(0, len(x), step):
                chunk = x[start:start + step]
                n = len(chunk)
                if n < step:
                    chunk = np.concatenate([chunk, np.repeat(chunk[-1:], step - n, 0)])
                outs.append(session.run(None, {meta.name: chunk})[0][:n])
            return np.concatenate(outs)

        ev._predictor = predict
        return ev

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, loader: DataLoader) -> dict[str, np.ndarray]:
        """Run inference once and return ``preds``, ``targets`` and ``probs``
        (``N x C`` class probabilities; two columns for binary models)."""
        if self.cache:
            try:
                return self._cache[loader]
            except (KeyError, TypeError):
                pass
        result = self._run(loader)
        if self.cache:
            try:
                self._cache[loader] = result
            except TypeError:  # not weak-referenceable
                pass
        return result

    def clear_cache(self) -> None:
        """Forget cached inference results."""
        self._cache = weakref.WeakKeyDictionary()

    def report(
        self,
        loader: DataLoader,
        class_names: Optional[list[str]] = None,
    ) -> dict:
        """
        Print full sklearn classification report.

        Returns:
            dict with keys: accuracy, macro_f1, weighted_f1, per_class_f1,
            roc_auc (None when it is undefined) and top_k_accuracy (k=5, or
            None with fewer than 3 classes).
        """
        res = self.evaluate(loader)
        preds, targets = res["preds"], res["targets"]
        labels = self._labels(class_names, res)
        report = classification_report(
            targets, preds, labels=labels, target_names=class_names, zero_division=0
        )
        print(report)
        per_class = f1_score(
            targets, preds, labels=labels, average=None, zero_division=0
        ).tolist()
        n_classes = res["probs"].shape[1]
        return {
            "accuracy": float((preds == targets).mean()),
            "macro_f1": float(
                f1_score(
                    targets, preds, labels=labels, average="macro", zero_division=0
                )
            ),
            "weighted_f1": float(
                f1_score(
                    targets, preds, labels=labels, average="weighted", zero_division=0
                )
            ),
            "per_class_f1": {
                (class_names[i] if class_names else str(i)): round(v, 4)
                for i, v in enumerate(per_class)
            },
            "roc_auc": self._roc_auc(res, labels),
            "top_k_accuracy": (
                self._top_k(res, min(5, n_classes - 1), labels)
                if n_classes > 2 else None
            ),
        }

    def confusion_matrix(
        self,
        loader: DataLoader,
        class_names: Optional[list[str]] = None,
        normalize: Optional[str] = "true",   # 'true' | 'pred' | 'all' | None
        figsize: tuple = (8, 6),
    ) -> Any:
        """
        Plot and return the confusion matrix figure (a matplotlib Figure).
        """
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        res = self.evaluate(loader)
        labels = self._labels(class_names, res)
        cm = confusion_matrix(
            res["targets"], res["preds"], labels=labels, normalize=normalize
        )
        fig, ax = plt.subplots(figsize=figsize)
        disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
        disp.plot(ax=ax, colorbar=True, cmap="Blues")
        ax.set_title("Confusion Matrix")
        plt.tight_layout()
        return fig

    def f1_per_class(
        self,
        loader: DataLoader,
        class_names: Optional[list[str]] = None,
    ) -> dict[str, float]:
        """
        Returns per-class F1 as a dict. Clean for logging to W&B or MLflow.
        """
        res = self.evaluate(loader)
        labels = self._labels(class_names, res)
        scores = f1_score(
            res["targets"], res["preds"], labels=labels, average=None, zero_division=0
        )
        return {
            (class_names[i] if class_names else str(i)): round(float(s), 4)
            for i, s in enumerate(scores)
        }

    def roc_auc(self, loader: DataLoader) -> Optional[float]:
        """ROC-AUC (one-vs-rest macro average for multiclass); None if undefined
        (e.g. only one class present)."""
        res = self.evaluate(loader)
        return self._roc_auc(res, self._labels(None, res))

    def top_k_accuracy(self, loader: DataLoader, k: int = 5) -> float:
        """Fraction of samples whose true class is among the k most likely."""
        res = self.evaluate(loader)
        return self._top_k(res, k, self._labels(None, res))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _labels(
        self, class_names: Optional[list[str]], res: dict[str, np.ndarray]
    ) -> Optional[list[int]]:
        if class_names is not None:
            return list(range(len(class_names)))
        if self.num_classes is not None:
            return list(range(self.num_classes))
        n = res["probs"].shape[1]
        return list(range(n)) if n >= 2 else None

    def _roc_auc(
        self, res: dict[str, np.ndarray], labels: Optional[list[int]]
    ) -> Optional[float]:
        probs, targets = res["probs"], res["targets"]
        if len(np.unique(targets)) < 2:
            return None  # undefined with a single class
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if probs.shape[1] == 2:
                    score = roc_auc_score(targets, probs[:, 1])
                else:
                    score = roc_auc_score(
                        targets, probs, multi_class="ovr", labels=labels
                    )
        except ValueError:
            return None
        return None if np.isnan(score) else float(score)

    def _top_k(
        self, res: dict[str, np.ndarray], k: int, labels: Optional[list[int]]
    ) -> float:
        return float(
            top_k_accuracy_score(res["targets"], res["probs"], k=k, labels=labels)
        )

    def _predict(self, inputs: torch.Tensor) -> np.ndarray:
        if self._predictor is not None:
            return self._predictor(inputs)
        assert self.model is not None
        out = self.model(inputs.to(self.device))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.detach().float().cpu().numpy()

    def _run(self, loader: DataLoader) -> dict[str, np.ndarray]:
        outputs, targets = [], []
        if self.model is not None:
            ctx: Any = export_mode(self.model, device=self.device)
        else:
            ctx = contextlib.nullcontext()
        with ctx, torch.no_grad():
            for batch in loader:
                inputs, target = batch[0], batch[1]
                outputs.append(self._predict(inputs))
                targets.append(np.asarray(target.detach().cpu().numpy()))
        logits = np.concatenate(outputs)
        target_arr = _class_targets(np.concatenate(targets))
        probs, preds = self._probs_and_preds(logits)
        return {"preds": preds, "targets": target_arr, "probs": probs}

    def _probs_and_preds(self, logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits = logits.astype(np.float64)
        if logits.ndim == 1 or logits.shape[1] == 1:
            p = 1.0 / (1.0 + np.exp(-logits.reshape(-1)))
            return np.stack([1 - p, p], axis=1), (p > self.threshold).astype(int)
        logits = logits.reshape(len(logits), -1)
        rows_are_probs = (
            np.all(logits >= 0) and np.allclose(logits.sum(axis=1), 1.0, atol=1e-3)
        )
        if rows_are_probs:
            probs = logits
        else:
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp = np.exp(shifted)
            probs = exp / exp.sum(axis=1, keepdims=True)
        return probs, probs.argmax(axis=1)

    def _infer(self, loader: DataLoader) -> tuple[list, list]:
        """Backward-compatible (preds, targets) lists."""
        res = self.evaluate(loader)
        return res["preds"].tolist(), res["targets"].tolist()


def _class_targets(targets: np.ndarray) -> np.ndarray:
    """Class indices from index, one-hot / probability, or float 0/1 targets."""
    if targets.ndim == 2 and targets.shape[1] > 1:
        return targets.argmax(axis=1)
    targets = targets.reshape(-1)
    if np.issubdtype(targets.dtype, np.floating):
        return np.rint(targets).astype(int)
    return targets.astype(int)
