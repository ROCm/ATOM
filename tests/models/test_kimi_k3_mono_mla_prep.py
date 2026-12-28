# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``ATOM_MONO_MLA_PREP``: an MLA layer's prep -- its attention seam, q_a /
kv_a, q_b, absorb, rope and KV-cache write -- as the tail of the preceding
layer's K2 (``kernels.stages.mla_prep``), host side.

GPU-free: the bind-time refusals and the decode entry of a folded layer. The
runner's side (which K2 builds carry the stages, a folded layer taking the
stages' outputs while replaying the production seam's allocations, the
stages' buffers and arguments) imports the FlyDSL kernels and is in
tests/gpu/models/test_kimi_k3_mono_mla_prep.py; whether the stages are right,
in tests/gpu/models/test_kimi_k3_mono_mla_prep_kernel.py.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.models.kimi_k3.mono.config import Dims

ROWS = 4
FP8 = torch.float8_e4m3fn


def test_bind_refuses_before_reading_the_seam():
    from atom.models.kimi_k3.mono import weights
    from atom.mono.runtime.consensus import MonoUnsupported

    sa = SimpleNamespace(fuse_input_norm_quant=True)
    off = SimpleNamespace(enabled=False, out_norm=None)
    layer = SimpleNamespace(self_attn=sa, self_attention_attn_res=off)
    with pytest.raises(MonoUnsupported, match="attention residuals off"):
        weights.bind_mla_prep(layer, 3, Dims(8))


@pytest.fixture
def model():
    with atom_without_aiter() as load:
        yield load("atom.models.kimi_k3.model")


def _prepped_context(model, monkeypatch, dummy=False):
    cache = torch.zeros(4, 576, dtype=torch.uint8)
    ctx = SimpleNamespace(
        context=SimpleNamespace(is_dummy_run=dummy),
        kv_cache_data={"layer_7": SimpleNamespace(k_cache=cache)},
        attn_metadata=SimpleNamespace(),
    )
    monkeypatch.setattr(model, "get_forward_context", lambda: ctx)
    return ctx, cache


def _no(*a, **k):
    pytest.fail("the production q prep / attention ran")


def _recorder(calls, out):
    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return out

    return record


def _attention(model, impl, **fields):
    """A `KimiFullAttention` stand-in over `impl` with the methods under test
    bound to it."""
    sa = SimpleNamespace(attn=SimpleNamespace(impl=impl), **fields)
    for name in ("forward_latent", "forward_prepped", "_dummy_attn_out"):
        setattr(sa, name, MethodType(getattr(model.KimiFullAttention, name), sa))
    return sa


def _dims(sa, monkeypatch, model):
    sa.num_local_heads, sa.kv_lora_rank, sa.v_head_dim = 12, 512, 8
    cfg = SimpleNamespace(torch_dtype=torch.bfloat16)
    monkeypatch.setattr(model, "get_current_atom_config", lambda: cfg)


def test_forward_latent_preps_and_decodes_through_the_mla_layer(model, monkeypatch):
    """The MLA layer's own decode q prep, from ``_mla_inputs``' q, q scale,
    kv (k_nope) and k_rope in that order, then its latent decode of that q_out
    against the same KV cache and metadata; g_proj's input passes through."""
    ctx, cache = _prepped_context(model, monkeypatch)
    hs, hs_scale, q, q_scale, kv, k_rope = (torch.zeros(1) for _ in range(6))
    positions, q_out, lat = torch.zeros(1), torch.zeros(1), torch.zeros(1)
    preps, decodes = [], []
    impl = SimpleNamespace(
        layer_num=7,
        forward_impl=_no,
        decode=_no,
        decode_q_out=_recorder(preps, q_out),
        decode_latent=_recorder(decodes, lat),
    )
    sa = _attention(
        model,
        impl,
        _mla_inputs=lambda p, x: (hs, hs_scale, q, q_scale, kv, k_rope),
        g_proj=_no,
    )
    got = sa.forward_latent(positions, "hidden")
    assert len(got) == 3 and all(a is b for a, b in zip(got, (lat, hs, hs_scale)))
    assert len(preps) == 1 and len(decodes) == 1
    args, kwargs = preps[0]
    want = (q, q_scale, kv, k_rope, positions, cache, ctx.attn_metadata)
    assert not kwargs and len(args) == 7
    assert all(a is b for a, b in zip(args, want))
    args, kwargs = decodes[0]
    assert not kwargs and len(args) == 3
    assert all(a is b for a, b in zip(args, (q_out, cache, ctx.attn_metadata)))


def test_forward_latent_dummy_run_returns_the_latent_shape(model, monkeypatch):
    _prepped_context(model, monkeypatch, dummy=True)
    hs, hs_scale = torch.zeros(1), torch.zeros(1)
    q = torch.zeros(ROWS, 3)
    impl = SimpleNamespace(
        layer_num=7, forward_impl=_no, decode_q_out=_no, decode_latent=_no
    )
    sa = _attention(
        model, impl, _mla_inputs=lambda p, x: (hs, hs_scale, q, None, None, None)
    )
    _dims(sa, monkeypatch, model)
    lat, x, xs = sa.forward_latent(torch.zeros(ROWS), "hidden")
    assert lat.shape == (ROWS, 12, 512) and lat.dtype == torch.bfloat16
    assert x is hs and xs is hs_scale


def test_forward_prepped_from_q_out(model, monkeypatch):
    """The decode starts from the stage's q_out (no q_proj, absorb or rope)
    against the layer's KV cache; the latent is returned as is."""
    ctx, cache = _prepped_context(model, monkeypatch)
    q_out = torch.zeros(ROWS, 16, 576, dtype=FP8)
    lat = torch.ones(ROWS, 12, 512)
    calls = []
    impl = SimpleNamespace(
        layer_num=7,
        forward_impl=_no,
        decode_q_out=_no,
        decode=_no,
        decode_latent=_recorder(calls, lat),
    )
    sa = _attention(model, impl, g_proj=_no)
    got = sa.forward_prepped(None, None, q_out, latent_out=True)
    assert got is lat and len(calls) == 1
    args, kwargs = calls[0]
    assert not kwargs and len(args) == 3
    assert all(a is b for a, b in zip(args, (q_out, cache, ctx.attn_metadata)))


def test_forward_prepped_gates_the_production_decode(model, monkeypatch):
    """Without ``latent_out``: the layer's own decode (v-up included) from the
    stage's q_out, then the output gate, unquantized (K2 reads a bf16 core
    against a bf16 or FP8 o_proj)."""
    ctx, cache = _prepped_context(model, monkeypatch)
    q_out = torch.zeros(ROWS, 16, 576, dtype=FP8)
    vup = torch.ones(ROWS, 64)
    calls = []
    impl = SimpleNamespace(
        layer_num=7,
        forward_impl=_no,
        decode_q_out=_no,
        decode_latent=_no,
        decode=_recorder(calls, vup),
    )
    gated = torch.full((ROWS, 64), 2.0)
    gates = []

    def gate(a, x, xs, fuse_o_quant=True):
        gates.append((a, x, xs, fuse_o_quant))
        return gated, torch.ones(ROWS)

    sa = _attention(model, impl, _gate=gate)
    got = sa.forward_prepped("x8", "xs", q_out)
    assert got is gated and len(calls) == 1
    assert len(gates) == 1 and gates[0][0] is vup
    assert gates[0][1:] == ("x8", "xs", False)
    args, kwargs = calls[0]
    assert not kwargs and len(args) == 3
    assert all(a is b for a, b in zip(args, (q_out, cache, ctx.attn_metadata)))


def test_dummy_run_attention_shapes(model, monkeypatch):
    sa = _attention(model, SimpleNamespace())
    _dims(sa, monkeypatch, model)
    assert sa._dummy_attn_out(ROWS, "cpu", latent=False).shape == (ROWS, 96)
    assert sa._dummy_attn_out(ROWS, "cpu", latent=True).shape == (ROWS, 12, 512)
