"""Tests for torchloop.edge.firmware (C header, arena, device budgets)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from torchloop.edge import firmware


def test_c_array_round_trip(tmp_path: Path) -> None:
    data = os.urandom(1000) + bytes(range(256))
    model = tmp_path / "model.tflite"
    model.write_bytes(data)

    header = firmware.to_c_array(model)

    assert header == tmp_path / "model.h"
    assert firmware.parse_c_array(header) == data
    text = header.read_text(encoding="utf-8")
    assert "#ifndef MODEL_H_" in text and "#endif" in text
    assert "alignas(16) const unsigned char g_model[]" in text
    assert f"const unsigned int g_model_len = {len(data)};" in text
    assert "Size: 1256 bytes" in text
    array_lines = [ln for ln in text.splitlines() if ln.startswith("  0x")]
    assert all(ln.count("0x") <= 12 for ln in array_lines)
    assert array_lines[0].count("0x") == 12


def test_c_array_custom_name_and_source(tmp_path: Path) -> None:
    model = tmp_path / "m.tflite"
    model.write_bytes(b"\x01\x02\x03")
    header = firmware.to_c_array(
        model, tmp_path / "inc" / "kws.h", var_name="kws_model", align=8,
        source_path=tmp_path / "kws.cc",
    )
    text = header.read_text(encoding="utf-8")
    assert "extern const unsigned char kws_model[];" in text
    source = (tmp_path / "kws.cc").read_text(encoding="utf-8")
    assert '#include "kws.h"' in source
    assert "alignas(8) const unsigned char kws_model[]" in source
    assert "kws_model_len = 3;" in source


def test_c_array_rejects_bad_identifier(tmp_path: Path) -> None:
    model = tmp_path / "m.tflite"
    model.write_bytes(b"\x00")
    with pytest.raises(ValueError, match="C identifier"):
        firmware.to_c_array(model, var_name="1bad-name")


def test_device_budget_fits_and_warns() -> None:
    ok = firmware.check_device_budget("esp32", 100_000, 50_000)
    assert ok["fits_flash"] and ok["fits_ram"]
    with pytest.warns(UserWarning, match="flash"):
        res = firmware.check_device_budget("stm32f4", 2 * 1024 * 1024, 1024)
    assert res["fits_flash"] is False and res["fits_ram"] is True
    with pytest.warns(UserWarning, match="arena"):
        res = firmware.check_device_budget("rp2040", 1024, 300 * 1024)
    assert res["fits_ram"] is False
    with pytest.raises(ValueError, match="unknown device"):
        firmware.check_device_budget("esp8266", 1, 1)


def test_all_profiles_present() -> None:
    expected = {"esp32", "esp32s3", "rp2040", "stm32f4", "stm32h7", "nrf52840",
                "arduino_nano33_ble"}
    assert expected <= set(firmware.DEVICE_PROFILES)


def test_estimate_tensor_arena_with_fake_interpreter(monkeypatch) -> None:
    import numpy as np

    from torchloop.edge import tflite as tfl

    class FakeInterp:
        def get_tensor_details(self):
            return [
                {"index": 0, "shape": np.array([1, 100]), "dtype": np.int8},
                {"index": 1, "shape": np.array([100, 100]), "dtype": np.int8},  # weight
                {"index": 2, "shape": np.array([1, 200]), "dtype": np.int8},
                {"index": 3, "shape": np.array([1, 10]), "dtype": np.int8},
            ]

        def _get_ops_details(self):
            return [
                {"inputs": [0, 1, -1], "outputs": [2]},
                {"inputs": [2], "outputs": [3]},
            ]

        def get_input_details(self):
            return [{"index": 0}]

        def get_output_details(self):
            return [{"index": 3}]

    monkeypatch.setattr(tfl, "load_interpreter", lambda *_a, **_k: FakeInterp())
    # peak live activations: step 0 = input(100) + t2(200) = 300 bytes;
    # x1.1 headroom + bookkeeping (64 * 4 tensors + 96 * 2 ops + 1024)
    arena = firmware.estimate_tensor_arena("m.tflite")
    assert arena == int(300 * 1.1) + 64 * 4 + 96 * 2 + 1024
