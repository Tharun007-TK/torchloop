"""Tests for torchloop.edge.estimate (Prompt 6)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from torchloop.edge import estimate_model
from torchloop.edge.estimate import _estimate_flops, _profile


def test_linear_on_3d_input_counts_every_row() -> None:
    # (1, 50, 16) -> 32: 50 rows x 16 x 32 MACs = 25600 MACs = 51200 FLOPs
    stats = estimate_model(nn.Linear(16, 32), (1, 50, 16))
    assert stats["macs"] == 25_600
    assert stats["flops"] == 51_200


def test_conv1d_and_depthwise() -> None:
    conv = nn.Conv1d(4, 8, kernel_size=3, padding=1)
    assert _profile(conv, (1, 4, 50), 4)["macs"] == 8 * 50 * 4 * 3
    dw = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8)
    assert _profile(dw, (1, 8, 10, 10), 4)["macs"] == 8 * 10 * 10 * 1 * 9


def test_conv_transpose() -> None:
    up = nn.ConvTranspose2d(4, 2, kernel_size=2, stride=2)
    # every input element is scattered into out_channels x kernel outputs
    assert _profile(up, (1, 4, 5, 5), 4)["macs"] == 4 * 5 * 5 * 2 * 4


def test_lstm_and_gru() -> None:
    lstm = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)
    macs = _profile(lstm, (2, 10, 8), 4)["macs"]
    assert macs == 2 * 10 * 4 * (8 * 16 + 16 * 16)
    gru = nn.GRU(input_size=8, hidden_size=16, num_layers=2, bidirectional=True)
    per_step = 2 * 3 * (8 * 16 + 16 * 16) + 2 * 3 * (32 * 16 + 16 * 16)
    assert _profile(gru, (10, 2, 8), 4)["macs"] == 10 * 2 * per_step


class Attn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(16, 2, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mha(x, x, x, need_weights=False)[0]


def test_multihead_attention_is_counted() -> None:
    macs = _profile(Attn(), (1, 10, 16), 4)["macs"]
    assert macs == 4 * 10 * 16 * 16 + 2 * 10 * 10 * 16


def test_batchnorm_and_pooling_add_flops() -> None:
    model = nn.Sequential(nn.BatchNorm2d(3), nn.MaxPool2d(2))
    stats = estimate_model(model, (1, 3, 8, 8))
    assert stats["macs"] == 0
    assert stats["flops"] == 2 * 192 + 192


def test_hooks_removed_and_training_restored_on_error() -> None:
    class Broken(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.fc(x)
            raise RuntimeError("boom")

    model = Broken().train()
    with pytest.raises(RuntimeError, match="boom"):
        estimate_model(model, (1, 4))
    assert model.training is True
    assert not model.fc._forward_hooks


def test_peak_activation_is_measured_not_guessed() -> None:
    model = nn.Sequential(nn.Linear(16, 1000), nn.ReLU(), nn.Linear(1000, 2))
    stats = estimate_model(model, (1, 16))
    # ReLU: 1000 in + 1000 out floats is the largest live pair
    assert stats["peak_activation_bytes"] == 2000 * 4


def test_dtype_changes_sizes() -> None:
    model = nn.Linear(100, 100)
    f32 = estimate_model(model, (1, 100), dtype="float32")
    f16 = estimate_model(model, (1, 100), dtype="float16")
    i8 = estimate_model(model, (1, 100), dtype="int8")
    assert f32["param_size_mb"] == pytest.approx(4 * i8["param_size_mb"], rel=1e-2)
    assert f16["peak_activation_bytes"] == 2 * i8["peak_activation_bytes"]
    with pytest.raises(ValueError, match="dtype"):
        estimate_model(model, (1, 100), dtype="int4")  # type: ignore[arg-type]


def test_mcu_profiles_report_fit() -> None:
    small = estimate_model(nn.Linear(16, 4), (1, 16), "esp32", dtype="int8")
    assert small["fits_flash"] is True and small["fits_ram"] is True
    assert small["flash_bytes"] == 68
    big = estimate_model(nn.Linear(2000, 1000), (1, 2000), "stm32f4")
    assert big["fits_flash"] is False  # 8 MB of float32 weights
    desktop = estimate_model(nn.Linear(16, 4), (1, 16))
    assert desktop["fits_flash"] is None
    assert desktop["latency_is_estimate"] is True


def test_estimate_flops_helper() -> None:
    assert _estimate_flops(nn.Linear(16, 32), (1, 50, 16)) == 51_200
