# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3 QKV chain gate at any rank head shape (CPU).

The build-time gate (``model._fused_qkv_chain_supported``) asks aiter about the rank's
own head shape -- its q, kv and index-q heads and hidden size -- so a TP1 rank under DP
attention (64 / 4 / 4) is served wherever aiter has rows for that shape, as a TP4 rank
(16 / 1 / 1) is. Per call (``SparseMHAPagedAttentionImpl._fused_qkv_chain``) the chain
writes q and index-q at the rank's widths when aiter takes the token count, and returns
None (the caller then runs the QKV linear on the same MXFP8 input) when it does not."""

import inspect
import sys
import types

import pytest
import torch
from aiter_stub import atom_under_stubs

# AITER, Triton and FlyDSL are stand-ins: nothing is launched here
with atom_under_stubs() as _load:
    am = _load("atom.model_ops.attention_mha")
    mm = _load("atom.models.minimax_m3.model")
    _sp = _load("atom.distributed.ulysses_sp")
    _plugin = _load("atom.plugin.prepare")

H, HD = 6144, 128
SHAPES = {"tp4": (16, 1, 1), "tp1_dp_attention": (64, 4, 4)}  # q, kv, index-q heads


class _Aiter:
    """Stand-in for aiter's chain module: records what it was asked and launched."""

    def __init__(self, takes):
        self.takes = takes
        self.asked = []
        self.launched = []

    def mxfp8_qkv_chain_supported(self, m, nq, nkv, hd, rot, hidden, num_index_heads=1):
        self.asked.append((m, nq, nkv, hd, rot, hidden, num_index_heads))
        return self.takes

    def mxfp8_qkv_norm_rope_nvfp4_insert(self, *args, num_index_heads=1, **kwargs):
        q_out, index_q = args[18], args[19]
        self.launched.append(
            (tuple(q_out.shape), tuple(index_q.shape), num_index_heads)
        )


@pytest.fixture(autouse=True)
def _loaded_modules(monkeypatch):
    """The gate's and the chain's lazy imports get the modules loaded above."""
    for module in (am, mm, _sp, _plugin):
        monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.fixture
def aiter_chain(monkeypatch):
    def install(takes):
        fake = _Aiter(takes)
        monkeypatch.setitem(
            sys.modules,
            "aiter.ops.flydsl.mxfp8_qkv_rope_nvfp4_gfx1250",
            types.SimpleNamespace(
                mxfp8_qkv_chain_supported=fake.mxfp8_qkv_chain_supported,
                mxfp8_qkv_norm_rope_nvfp4_insert=fake.mxfp8_qkv_norm_rope_nvfp4_insert,
            ),
        )
        return fake

    return install


def _attn(nq, nkv, niq):
    impl = object.__new__(am.SparseMHAPagedAttentionImpl)
    return types.SimpleNamespace(
        skip_index_topk=False,
        num_heads=nq,
        num_kv_heads=nkv,
        num_idx_heads=niq,
        head_dim=HD,
        idx_head_dim=HD,
        hidden_size=H,
        rotary_emb=types.SimpleNamespace(rotary_dim=64),
        attn=types.SimpleNamespace(impl=impl, per_token_fp8_out=False),
    )


@pytest.fixture
def build_env(monkeypatch):
    monkeypatch.setattr(mm.envs, "ATOM_M3_FUSED_QKV_CHAIN", True, raising=False)
    monkeypatch.setattr(_sp, "get_sp_world_size", lambda: 1)
    monkeypatch.setattr(_plugin, "is_plugin_mode", lambda: False)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("takes", [True, False])
def test_build_gate_asks_for_the_rank_head_shape(aiter_chain, build_env, shape, takes):
    nq, nkv, niq = SHAPES[shape]
    fake = aiter_chain(takes)
    assert mm._fused_qkv_chain_supported(_attn(nq, nkv, niq)) is takes
    assert fake.asked == [(1, nq, nkv, HD, 64, H, niq)]


def _impl(nq, nkv, niq):
    n = (nq + 2 * nkv + niq + 1) * HD
    linear = types.SimpleNamespace(
        weight=torch.zeros(n, 4, dtype=torch.float8_e4m3fn),
        weight_scale=None,
        native_a8_group_rows=1,
    )
    linear.weight.is_shuffled = True
    return types.SimpleNamespace(
        fused_qkv_linear=(linear,),
        kv_nvfp4=True,
        index_scale=object(),
        index_cache=object(),
        skip_index_topk=False,
        num_heads=nq,
        head_dim=HD,
        num_kv_heads=nkv,
        num_idx_heads=niq,
        index_q_size=niq * HD,
        index_head_dim=HD,
        rotary_emb=types.SimpleNamespace(rotary_dim=64),
        q_norm=types.SimpleNamespace(weight=None, variance_epsilon=1e-6),
        k_norm=types.SimpleNamespace(weight=None),
        index_q_norm=types.SimpleNamespace(weight=None),
        index_k_norm=types.SimpleNamespace(weight=None),
        qkv_production_k_order=False,
        _aq1_decode=lambda n: None,  # no indexer CP group: the plain chain
    )


def _call(impl, rows):
    x = torch.zeros(rows, H, dtype=torch.float8_e4m3fn)
    xs = torch.zeros(rows, H // 32, dtype=torch.uint8)
    fn = am.SparseMHAPagedAttentionImpl._fused_qkv_chain
    rest = len(inspect.signature(fn).parameters) - 3  # self, x, x_scale
    return fn(impl, x, xs, *([None] * rest))


@pytest.mark.parametrize("shape", SHAPES)
def test_call_writes_q_at_the_rank_widths(aiter_chain, monkeypatch, shape):
    nq, nkv, niq = SHAPES[shape]
    fake = aiter_chain(True)
    monkeypatch.setattr(mm, "_minimax_m3_cos_sin_cache", lambda rotary, q: None)
    out = _call(_impl(nq, nkv, niq), rows=96)
    assert out is not None
    q_out, index_q = out
    assert tuple(q_out.shape) == (96, nq * HD) and tuple(index_q.shape) == (
        96,
        niq * HD,
    )
    assert fake.asked[-1] == (96, nq, nkv, HD, 64, H, niq)
    assert fake.launched == [((96, nq * HD), (96, niq * HD), niq)]


@pytest.mark.parametrize("shape", SHAPES)
def test_call_aiter_declines_returns_to_the_qkv_linear(aiter_chain, shape):
    nq, nkv, niq = SHAPES[shape]
    fake = aiter_chain(False)  # e.g. a token count past the shape's rows
    assert _call(_impl(nq, nkv, niq), rows=256) is None
    assert fake.asked == [(256, nq, nkv, HD, 64, H, niq)] and fake.launched == []
