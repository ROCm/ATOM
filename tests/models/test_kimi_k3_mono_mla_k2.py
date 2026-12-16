# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2 on Kimi-K3's full-attention (MLA) layers.

K2 is ``o_proj`` plus everything after it, none of which is KDA's. A
full-attention layer keeps its production attention up to ``o_proj``'s input
and hands the rest of the layer to K2. These tests pin which layers bind. What
a step does with them (the K3 mono runner, which imports FlyDSL and AITER's
kernels) and the model's ``forward_pre_o`` are checked in
tests/gpu/models/test_kimi_k3_mono_mla_k2.py. Whether K2 is right on those
layers (per-layer error, step time, GSM8K) needs a GPU.
"""

from types import SimpleNamespace

import pytest

from atom.models.kimi_k3.mono.config import layer_block
from atom.mono.runtime.consensus import MonoUnsupported

LAYERS = 93  # Kimi-K3
# the full-attention layers (config.json linear_attn_config.kda_layers is 1-based
# and lists the others)
MLA_LAYERS = [i for i in range(LAYERS) if i % 4 == 3] + [92]


def test_no_full_attention_layer_closes_a_block():
    """K2 restarts the prefix only on a block-write layer, and the MLA path does
    not bank a block, so every MLA layer must be a plain one with a block behind
    it."""
    assert len(MLA_LAYERS) == 24
    for i in MLA_LAYERS:
        before, write_idx = layer_block(i)
        assert write_idx == -1, i
        assert before >= 1, i


# ----------------------------------------------------------------- bind_model
def _layer(*, linear, ffn=True):
    layer = SimpleNamespace(is_linear_attn=linear)
    if ffn:
        layer.block_sparse_moe = object()
    return layer


def _model(n: int, full: tuple[int, ...] = (3,)):
    """Layer 0 dense, ``full`` full-attention, the rest KDA."""
    layers = [
        _layer(linear=True, ffn=False) if i == 0 else _layer(linear=i not in full)
        for i in range(n)
    ]
    return SimpleNamespace(layers=layers)


@pytest.fixture
def stub_binds(monkeypatch):
    from atom.models.kimi_k3.mono import weights

    monkeypatch.setattr(
        weights, "bind_kda", lambda layer, lid, dims: SimpleNamespace(layer_id=lid)
    )
    monkeypatch.setattr(
        weights,
        "bind_moe",
        lambda layer, lid, dims, rank: SimpleNamespace(
            layer_id=lid, write_idx=layer_block(lid)[1]
        ),
    )
    return weights


def test_full_attention_layers_get_k2_alone(stub_binds):
    plans = stub_binds.bind_model(_model(6), None, 0)
    assert [p.mono for p in plans] == [False, True, True, False, True, True]
    assert [p.ffn_only for p in plans] == [False, False, False, True, False, False]
    assert plans[3].kda is None and plans[3].moe.layer_id == 3
    # layer 0 is dense: it never gets K2
    assert (plans[0].kda, plans[0].moe) == (None, None)


def test_a_full_attention_layer_that_closes_a_block_keeps_production_k2(
    stub_binds, caplog
):
    """One layer's refusal must not take the KDA layers' mono down with it."""
    with caplog.at_level("WARNING", logger="atom"):
        plans = stub_binds.bind_model(_model(13, full=(3, 12)), None, 0)
    assert (plans[12].kda, plans[12].moe) == (None, None)
    assert plans[3].ffn_only and plans[1].mono
    assert "layer 12 keeps its production K2" in caplog.text
    assert "closes a block" in caplog.text


def test_the_block_check_runs_before_bind_moe_allocates(stub_binds, monkeypatch):
    seen = []
    monkeypatch.setattr(
        stub_binds,
        "bind_moe",
        lambda layer, lid, dims, rank: (
            seen.append(lid)
            or SimpleNamespace(layer_id=lid, write_idx=layer_block(lid)[1])
        ),
    )
    stub_binds.bind_model(_model(13, full=(3, 12)), None, 0)
    assert 12 not in seen and 3 in seen


def test_a_failing_bind_moe_on_a_full_attention_layer_falls_back_alone(
    stub_binds, monkeypatch
):
    real = stub_binds.bind_moe

    def flaky(layer, lid, dims, rank):
        if lid == 3:
            raise MonoUnsupported("o_proj must use per-token FP8")
        return real(layer, lid, dims, rank)

    monkeypatch.setattr(stub_binds, "bind_moe", flaky)
    plans = stub_binds.bind_model(_model(8, full=(3, 7)), None, 0)
    assert (plans[3].kda, plans[3].moe) == (None, None)
    assert plans[7].ffn_only and plans[1].mono and plans[4].mono


def test_no_kda_layer_still_refuses(stub_binds):
    model = SimpleNamespace(
        layers=[_layer(linear=True, ffn=False), _layer(linear=False)]
    )
    with pytest.raises(MonoUnsupported, match="no layer takes the kernels"):
        stub_binds.bind_model(model, None, 0)
