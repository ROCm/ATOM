# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The copies a Qwen3.8 hyper-connection derives from its weights at load --
`fused_w_cat` and the interleaved up weight `hc_silu_up_mix` reads -- follow
the weights through a sync and through a release and resume of their memory."""

import types

import pytest
import torch
from aiter_stub import atom_without_aiter

HIDDEN, HC, LOWRANK = 8, 4, 4


def _interleave(w_up, hc):
    """A stand-in permutation for the aiter kernel's stream-minor layout."""
    return w_up.view(hc, -1, w_up.shape[1]).transpose(0, 1).reshape(w_up.shape)


@pytest.fixture(scope="module")
def impl():
    with atom_without_aiter() as load:
        yield types.SimpleNamespace(
            linear=load("atom.model_ops.linear"),
            hyperconnection=load("atom.model_ops.qwen4_exp.hyperconnection"),
        )


@pytest.fixture
def hyperconnection(monkeypatch, impl):
    module = impl.hyperconnection
    group = types.SimpleNamespace(rank_in_group=0, world_size=1)
    monkeypatch.setattr(impl.linear, "get_tp_group", lambda: group)
    monkeypatch.setattr(module, "get_gfx_runtime", lambda: "gfx1250")
    monkeypatch.setattr(module, "hc_silu_up_mix", lambda *a: None)
    monkeypatch.setattr(module, "hc_interleave_up_weight", _interleave)
    return module


def _hc(module, monkeypatch, fused="1"):
    monkeypatch.setenv("ATOM_QWEN38_HC_SILU_UP_MIX", fused)
    hc = module.Qwen4ExpHyperConnection(HIDDEN, HC, LOWRANK)
    with torch.no_grad():
        for p in hc.parameters():
            p.normal_()
    hc.process_weights_after_loading()
    return hc


def _sync(hc, fill):
    """What a sync does: every parameter written in place, then the hook."""
    for p in hc.parameters():
        p.data.fill_(fill)
    hc.refresh_derived_weights()


def _assert_derived(hc):
    down = hc.input_mix_weight_down.weight
    inject = hc.block_inject_weight.weight
    assert torch.equal(hc.fused_w_cat, torch.cat([down, inject]))
    assert down.data_ptr() == hc.fused_w_cat.data_ptr()
    up = hc.input_mix_weight_up.weight
    assert torch.equal(hc.w_up_interleaved, _interleave(up, HC))


def test_a_sync_refreshes_the_interleaved_up_weight_in_place(
    hyperconnection, monkeypatch
):
    hc = _hc(hyperconnection, monkeypatch)
    _assert_derived(hc)
    addresses = hc.fused_w_cat.data_ptr(), hc.w_up_interleaved.data_ptr()
    _sync(hc, 3.0)
    _assert_derived(hc)
    assert (hc.fused_w_cat.data_ptr(), hc.w_up_interleaved.data_ptr()) == addresses


@pytest.mark.parametrize("fused", ["1", "0"])
def test_released_memory_takes_the_derived_copies_and_resume_rebuilds_them(
    hyperconnection, monkeypatch, fused
):
    hc = _hc(hyperconnection, monkeypatch, fused)
    # As MemoryManagerMixin._release_weights / _resume_weights treat parameters.
    meta = {n: (p.shape, p.dtype) for n, p in hc.named_parameters()}
    for p in hc.parameters():
        p.data = torch.empty(0, dtype=p.dtype)
    hc.release_weight_memory()
    assert hc.fused_w_cat is None and hc.w_up_interleaved is None

    for n, p in hc.named_parameters():
        p.data = torch.empty(meta[n][0], dtype=meta[n][1])
    hc.resume_weight_memory()
    assert (hc.w_up_interleaved is None) == (fused == "0")
    addresses = hc.fused_w_cat.data_ptr()
    _sync(hc, 5.0)
    if fused == "1":
        _assert_derived(hc)
    else:
        assert hc.fused_w_cat.eq(5.0).all()
    assert hc.fused_w_cat.data_ptr() == addresses


def test_a_resume_with_nothing_released_moves_nothing(hyperconnection, monkeypatch):
    hc = _hc(hyperconnection, monkeypatch)
    before = hc.fused_w_cat.data_ptr(), hc.w_up_interleaved.data_ptr()
    hc.resume_weight_memory()
    assert (hc.fused_w_cat.data_ptr(), hc.w_up_interleaved.data_ptr()) == before
    _assert_derived(hc)
