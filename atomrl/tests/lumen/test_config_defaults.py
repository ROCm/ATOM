# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The SDPA and norm switches of LumenConfig are off by default and count as features."""

import types

import pytest
from atomrl.lumen.config import LumenConfig

SWITCHES = (
    "hf_attn_mask_fallback",
    "sdpa_drop_true_masks",
    "sdpa_aiter_backward",
    "sdpa_aiter_backward_deterministic",
    "aiter_layernorm",
)


def test_switches_default_off():
    cfg = LumenConfig()
    assert {k: getattr(cfg, k) for k in SWITCHES} == dict.fromkeys(SWITCHES, False)


@pytest.mark.parametrize("switch", SWITCHES)
def test_switches_count_as_features(monkeypatch, switch):
    # the quantization config imports AITER; nothing here is quantized
    monkeypatch.setattr(
        LumenConfig, "quant_config", types.SimpleNamespace(is_quantized=False)
    )
    assert not LumenConfig().has_any_features
    assert LumenConfig(**{switch: True}).has_any_features
