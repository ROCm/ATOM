# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Which K/V + index writes of MiniMax-M3's sparse attention take its own kernel (ATOM_MINIMAX_M3_FLY_QK_NORM), and
that a call it declines runs aiter's. Both kernels are stand-ins, so this runs in the CPU job; the bytes are
``test_minimax_m3_qk_norm_insert_gpu.py``'s."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

HEADS, D, ROWS = 2, 4, 3


@pytest.fixture(scope="module")
def mha():
    with atom_without_aiter() as load:
        load("atom.model_ops.minimax_m3.sparse_attn")
        yield load("atom.model_ops.attention_mha")


def _write(mha, monkeypatch, fly, partials=None, **changes):
    """One `rope_cache` of an NVFP4 K/V + FP4 index layer; returns the kernels that ran, the q and the layer."""
    ran = []

    def runs(name, result=None):
        return lambda *args, **kw: ran.append(name) or result

    model = ModuleType("atom.models.minimax_m3.model")
    model._minimax_m3_cos_sin_cache = lambda *args: None
    monkeypatch.setitem(sys.modules, model.__name__, model)
    monkeypatch.setattr(
        mha.ext_kernels.aiter("ops.fused_qknorm_idxrqknorm"),
        "fused_qknorm_idxrqknorm",
        runs("aiter"),
        raising=False,
    )
    monkeypatch.setattr(mha, "claim_qkv_splitk_partials", lambda qkv: partials)
    monkeypatch.setattr(mha, "aiter_qknorm_takes_partials", lambda *args: True)
    kernel = None if fly is None else runs("fly", fly)
    monkeypatch.setattr(mha, "_fly_qk_norm_insert", lambda: kernel)
    impl = object.__new__(mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    fields = {
        "num_heads": HEADS,
        "num_kv_heads": 1,
        "head_dim": D,
        "num_idx_heads": 1,
        "index_q_size": D,
        "index_head_dim": D,
        "kv_cache_dtype": "fp8",
        "kv_nvfp4": True,
        "index_cache_dtype": "v4g_fp4",
        "index_cache": "index",
        "index_scale": "index_scale",
        "index_stage": torch.zeros(1, 128, D),
        "index_stage_slots": torch.arange(128),
        "skip_index_topk": False,
        "layer_num": 0,
        "qkv_chain_codes": {},
        "_fused_x_scale": None,
        "rotary_emb": SimpleNamespace(rotary_dim=D),
        "q_norm": norm,
        "k_norm": norm,
        "index_q_norm": norm,
        "index_k_norm": norm,
    }
    for name, value in {**fields, **changes}.items():
        setattr(impl, name, value)
    cache = torch.zeros(1, 1, 128, D // 2)
    layer = SimpleNamespace(k_cache=cache, v_cache=cache, k_scale=cache, v_scale=cache)
    ctx = SimpleNamespace(
        attn_metadata=SimpleNamespace(slot_mapping=torch.arange(ROWS)),
        kv_cache_data={"layer_0": layer},
    )
    qkv = torch.zeros(ROWS, (HEADS + 4) * D, dtype=torch.bfloat16)
    q, *_ = impl.rope_cache(None, None, None, qkv, torch.arange(ROWS), ctx)
    return ran, q, impl


def test_takes_the_write_and_hands_on_its_queries(mha, monkeypatch):
    ran, q, impl = _write(mha, monkeypatch, fly=True)
    assert ran == ["fly"]
    assert q.shape == (ROWS, HEADS, D)
    assert impl._index_q.shape == (ROWS, 1, D)


@pytest.mark.parametrize(
    "case, want",
    [
        ({"fly": None}, ["aiter"]),  # the switch is off
        ({"fly": False}, ["fly", "aiter"]),  # a layout it declines
        ({"fly": True, "partials": "partials"}, ["aiter"]),  # a deferred split-K qkv
    ],
)
def test_other_writes_run_aiters(mha, monkeypatch, case, want):
    ran, _, impl = _write(mha, monkeypatch, **case)
    assert ran == want
    assert impl._index_q.shape == (ROWS, 1, D)


@pytest.mark.parametrize("on", [False, True])
def test_the_switch(mha, monkeypatch, on):
    monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_QK_NORM", str(int(on)))
    mha._fly_qk_norm_insert.cache_clear()
    try:
        assert (mha._fly_qk_norm_insert() is not None) is on
    finally:
        mha._fly_qk_norm_insert.cache_clear()
