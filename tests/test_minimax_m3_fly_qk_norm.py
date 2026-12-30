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


def _write(mha, monkeypatch, fly, partials=None, front=None, **changes):
    """One `rope_cache` of an NVFP4 K/V + FP4 index layer; returns the kernels that ran, the q and the layer.
    ``front``: the layer gets its QKV GEMM's MXFP8 input (ATOM_MINIMAX_M3_QKV_HEAD_NORM); whether the GEMM with the
    insert takes it."""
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

    def kernel(*args, gemm, **kw):
        ran.append("fly" if gemm is None else "fly, the GEMM in it")
        return fly

    monkeypatch.setattr(
        mha, "_fly_qk_norm_insert", lambda: None if fly is None else kernel
    )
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
    if front is not None:
        impl._fused_x_scale = torch.zeros(ROWS, 1)
        impl.fused_qkv_linear = (lambda codes, x_scale: ran.append("gemm") or qkv,)
        impl._qkv_head_norm = lambda *args: (
            SimpleNamespace(qkv=qkv, q_gain=args[-1]) if front else None
        )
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


@pytest.mark.parametrize(
    "fly, front, want",
    [
        (True, True, ["fly, the GEMM in it"]),
        (True, False, ["gemm", "fly"]),  # a short step
        # declined, with nothing launched: as from the plain GEMM's projection
        (False, True, ["fly, the GEMM in it", "gemm", "fly", "aiter"]),
        (None, False, ["gemm", "aiter"]),
    ],
)
def test_the_gemm_with_the_insert_runs_from_its_host_side(
    mha, monkeypatch, fly, front, want
):
    ran, q, _ = _write(mha, monkeypatch, fly=fly, front=front)
    assert ran == want
    assert q.shape == (ROWS, HEADS, D)


@pytest.mark.parametrize(
    "fly, front, want",
    [
        (True, True, 0.125),
        (True, False, 1.0),  # the plain GEMM's q
        (False, True, 1.0),  # declined: the plain GEMM's as well
    ],
)
def test_the_attention_hears_what_its_query_was_multiplied_by(
    mha, monkeypatch, fly, front, want
):
    """ATOM_MINIMAX_M3_QKV_SCALED_QUERY: only the GEMM with the insert has the step's factor, and nothing is left of the
    last step's."""
    changes = {"_query_gain": lambda rows, ctx: 0.125, "_q_gain": 0.5}
    *_, impl = _write(mha, monkeypatch, fly=fly, front=front, **changes)
    assert impl._q_gain == want


@pytest.mark.parametrize("on", [False, True])
def test_aiters_chain_is_asked_only_by_its_own_switch(mha, monkeypatch, on):
    """ATOM_M3_FUSED_QKV_CHAIN: first, and where it declines the GEMM with the insert has its turn."""
    monkeypatch.setenv("ATOM_M3_FUSED_QKV_CHAIN", str(int(on)))
    asked = []
    ran, *_ = _write(
        mha,
        monkeypatch,
        fly=True,
        front=True,
        _fused_qkv_chain=lambda *args: asked.append(args),
    )
    assert ran == ["fly, the GEMM in it"] and len(asked) == on


@pytest.mark.parametrize("on", [False, True])
def test_the_switch(mha, monkeypatch, on):
    monkeypatch.setenv("ATOM_MINIMAX_M3_FLY_QK_NORM", str(int(on)))
    mha._fly_qk_norm_insert.cache_clear()
    try:
        assert (mha._fly_qk_norm_insert() is not None) is on
    finally:
        mha._fly_qk_norm_insert.cache_clear()
