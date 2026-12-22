# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_QWEN38_MTP_EXPERTS_MXFP4: only the drafter's routed experts quantize
online to MXFP4, only when asked, and only on gfx950."""

import pytest
from aiter_stub import atom_without_aiter

_EXPERTS = "mtp.layers.0.mlp.experts"


@pytest.fixture(scope="module")
def impl():
    with atom_without_aiter() as load:
        yield load("atom.models.qwen4_exp_mtp"), load("atom.config")


def _policy(impl, monkeypatch, flag, gfx):
    mtp, config = impl
    monkeypatch.setenv("ATOM_QWEN38_MTP_EXPERTS_MXFP4", flag)
    monkeypatch.setattr(mtp, "get_gfx_runtime", lambda: gfx)
    return mtp, mtp._UnquantizedMTPQuantizationConfig(config.QuantizationConfig())


@pytest.mark.parametrize(
    "flag, gfx, mxfp4",
    [("0", "gfx950", False), ("1", "gfx950", True), ("1", "gfx942", False)],
)
def test_routed_experts_quantize_online(impl, monkeypatch, flag, gfx, mxfp4):
    mtp, policy = _policy(impl, monkeypatch, flag, gfx)
    spec = policy.get_layer_quant_config(_EXPERTS, use_online_quant=True)
    assert (spec == mtp._mxfp4_online_spec()) is mxfp4
    assert (spec.quant_dtype == policy.torch_dtype) is not mxfp4


@pytest.mark.parametrize(
    "name, online",
    [
        (_EXPERTS, False),
        ("mtp.layers.0.mlp.shared_expert.gate_up_proj", True),
        ("mtp.layers.0.self_attn.qkv_proj", True),
        ("mtp.fc_hidden", True),
    ],
)
def test_everything_else_in_the_drafter_stays_unquantized(
    impl, monkeypatch, name, online
):
    mtp, policy = _policy(impl, monkeypatch, "1", "gfx950")
    spec = policy.get_layer_quant_config(name, use_online_quant=online)
    assert spec == mtp.LayerQuantConfig(quant_dtype=policy.torch_dtype)
