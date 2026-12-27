# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Selection and fallbacks of the NoPE decode q tail (`NopeQTail`), which hands
a QREP decode's query and KV write to AITER's
fused_bf16_bmm_rope_cat_quant_pad_cache_mla. The GPU byte comparison with the
default path is tests/gpu/model_ops/test_mla_nope_q_tail.py."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import stubbed_aiter

with stubbed_aiter(
    "aiter.ops",
    "aiter.ops.triton",
    "aiter.ops.triton.fusions",
    "aiter.ops.triton.fusions.fused_kv_cache",
    "aiter.ops.triton.utils",
    "aiter.ops.triton.utils._triton",
):
    from atom.model_ops.mla_fused import q_out_writer as W

FP8 = torch.float8_e4m3fn
T, H, P, PE, L = 5, 96, 128, 64, 512
OP = "aiter.ops.triton.fusions.fused_bf16_bmm_cat_quant_pad_mla"


@pytest.fixture
def kernel(monkeypatch):
    """AITER's op as `NopeQTail.__init__` imports it, recording launches."""
    launches = []

    def op(*args, **kwargs):
        launches.append((args, kwargs))
        return kwargs["out"]

    module = SimpleNamespace(fused_bf16_bmm_rope_cat_quant_pad_cache_mla=op)
    monkeypatch.setitem(sys.modules, OP, module)
    return launches


def _layer(**over):
    nope = W.NoPositionalRotaryEmbedding
    rope = nope.__new__(nope)
    rope.__dict__.update(
        cos_sin_row=torch.ones(1, PE, dtype=torch.bfloat16), is_neox_style=True
    )
    layer = SimpleNamespace(
        rotary_emb=rope,
        _absorb_q_pack_enabled=True,
        kv_cache_dtype="fp8",
        kv_shuffled=False,
        use_seg_mla=False,
        qk_nope_head_dim=P,
        qk_rope_head_dim=PE,
        kv_lora_rank=L,
        _fused_q_head_pad=False,
        # The writer was picked from the absorb decision; a step does not ask it.
        _absorb_into_q_out=lambda *a: pytest.fail("absorb gate asked per step"),
        W_K_qrep=torch.empty(H, L, P, dtype=torch.bfloat16),
        _q_scale=torch.ones(1),
        _k_scale=torch.ones(1),
    )
    layer.__dict__.update(over)
    return layer


@pytest.mark.parametrize(
    "change,selected",
    [
        ({}, True),
        # BF16 absorb, no FP4 BMM, QREP, unshuffled KV, gfx950 and the shape
        # checks: `MLAAttention._absorb_q_pack_enabled` (test_mla_prefill_wiring).
        ({"_absorb_q_pack_enabled": False}, False),
        ({"rotary_emb": object()}, False),
        ({"use_seg_mla": True}, False),
        ({"_fused_q_head_pad": True}, False),
        ({"qk_rope_head_dim": 48}, False),
        ({"qk_rope_head_dim": 1}, False),
        ({"kv_cache_dtype": "auto"}, False),
    ],
)
def test_selected_from_the_absorb_decision_for_a_nope_layer(
    kernel, monkeypatch, change, selected
):
    # Everything the absorb decision reads from the environment says yes; the
    # layer's own decision is what picks the tail.
    monkeypatch.setenv("ATOM_MLA_ABSORB_BF16", "1")
    monkeypatch.setenv("ATOM_USE_TRITON_MXFP4_BMM", "0")
    writer = W.select_decode_q_writer(_layer(**change))
    assert isinstance(writer, W.NopeQTail) == selected


def _step(layer, use_qrep=True, slots=T, positions=T, cache_dtype=FP8, cache_rows=64):
    def project(x, **kw):
        assert kw == {"x_scale": "scale", "group": True, "k_up_proj": False}
        q = torch.randn(T, H, P + PE, dtype=torch.bfloat16)
        return q.split([P, PE], dim=-1)

    layer._q_proj_and_k_up_proj = project
    md = SimpleNamespace(
        dtype_q=FP8, slot_mapping=torch.arange(slots, dtype=torch.int64)
    )
    return W.NopeQTail().prepare(
        layer,
        q=torch.empty(T, 7),
        q_scale="scale",
        k_nope=torch.empty(T, 1, L, dtype=torch.bfloat16),
        k_rope=torch.empty(T, 1, PE, dtype=torch.bfloat16),
        positions=torch.arange(positions),
        kv_cache=torch.empty(cache_rows, L + PE, dtype=cache_dtype),
        attn_metadata=md,
        use_qrep=use_qrep,
    )


def test_eligible_step_writes_q_out_and_cache_in_one_launch(
    kernel, monkeypatch, caplog
):
    monkeypatch.setattr(W.NopeQTail, "_logged", False)
    layer = _layer()
    with caplog.at_level("INFO", logger="atom"):
        out = _step(layer)
        _step(layer)
    assert [r.getMessage() for r in caplog.records] == [
        "MLA decode q tail: q_out and the KV rows in one kernel"
    ]
    assert out.rope_cache_done and out.q_nope is None and out.q_rope is None
    assert out.q_out.shape == (T, H, L + PE) and out.q_out.dtype == FP8
    args, kwargs = kernel[0]
    q_nope, w_uk_t, q_pe, q_scale, kv_c, k_pe, cache, slots, k_scale = args[:9]
    positions, table, neox = args[9:]
    assert q_nope.shape == (H, T, P) and w_uk_t.shape == (H, P, L)
    assert w_uk_t.data_ptr() == layer.W_K_qrep.data_ptr()
    assert q_pe.shape == (T, H, PE) and kv_c.shape == (T, L) and k_pe.shape == (T, PE)
    assert cache.shape == (64, 1, L + PE) and slots.numel() == T == positions.numel()
    assert q_scale is layer._q_scale and k_scale is layer._k_scale
    assert table is layer.rotary_emb.cos_sin_row and neox is True
    assert kwargs == {"out": out.q_out}


@pytest.mark.parametrize(
    "case", ["no_qrep", "empty_cache", "bf16_cache", "slots", "positions"]
)
def test_any_other_step_keeps_the_default_path(kernel, case):
    out = _step(
        _layer(),
        use_qrep=case != "no_qrep",
        slots=T + 3 if case == "slots" else T,
        positions=T + 1 if case == "positions" else T,
        cache_dtype=torch.bfloat16 if case == "bf16_cache" else FP8,
        cache_rows=0 if case == "empty_cache" else 64,
    )
    assert out is None and not kernel


def test_the_identity_row_is_one_bf16_cos_sin_row():
    rope = W.NoPositionalRotaryEmbedding(PE, PE, 16, 10000.0)
    row = rope.cos_sin_row
    assert row.dtype == torch.bfloat16 and row.shape == (1, PE)
    assert torch.equal(row[0, : PE // 2], torch.ones(PE // 2, dtype=torch.bfloat16))
    assert torch.equal(row[0, PE // 2 :], torch.zeros(PE // 2, dtype=torch.bfloat16))


def test_every_layer_shares_one_identity_table():
    a = W.NoPositionalRotaryEmbedding(PE, PE, 16, 10000.0)
    b = W.NoPositionalRotaryEmbedding(PE, PE, 16, 10000.0)
    assert a.cos_cache.data_ptr() == b.cos_cache.data_ptr()
    assert a.sin_cache.data_ptr() == b.sin_cache.data_ptr()
    assert a.cos_cache.shape == (16, 1, 1, PE // 2)
    assert torch.equal(a.cos_cache, torch.ones_like(a.cos_cache))
    assert not a.sin_cache.any()
    longer = W.NoPositionalRotaryEmbedding(PE, PE, 32, 10000.0)
    assert longer.cos_cache.shape[0] == 32
    assert longer.cos_cache.data_ptr() != a.cos_cache.data_ptr()
