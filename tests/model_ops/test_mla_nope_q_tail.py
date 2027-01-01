# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`NopeQTail`'s selection and fallbacks; the GPU byte comparison with the
default path is tests/gpu/model_ops/test_mla_nope_q_tail.py."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as load:
    W = load("atom.model_ops.mla_fused.q_out_writer")

FP8 = torch.float8_e4m3fn
T, H, P, PE, L = 5, 96, 128, 64, 512
OP = "aiter.ops.triton.fusions.fused_bf16_bmm_cat_quant_pad_mla"
Q = torch.randn(T, H, P + PE, dtype=torch.bfloat16).split([P, PE], -1)


@pytest.fixture
def kernel(monkeypatch):
    monkeypatch.setitem(sys.modules, OP, mock.Mock())  # what NopeQTail imports
    return sys.modules[OP].fused_bf16_bmm_rope_cat_quant_pad_cache_mla


def _layer(**over):
    layer = SimpleNamespace(
        rotary_emb=W.NoPositionalRotaryEmbedding(PE, PE, 16, 10000.0),
        _absorb_q_pack_enabled=True,
        kv_cache_dtype="fp8",
        kv_shuffled=False,
        use_seg_mla=False,
        qk_rope_head_dim=PE,
        kv_lora_rank=L,
        _fused_q_head_pad=False,
        _absorb_into_q_out=lambda kv_cache, dtype_q: dtype_q == FP8,
        _q_proj_and_k_up_proj=mock.Mock(return_value=Q),
        W_K_qrep=torch.empty(H, L, P, dtype=torch.bfloat16),
        _q_scale=torch.ones(1),
        _k_scale=torch.ones(1),
    )
    layer.__dict__.update(over)
    return layer


@pytest.mark.parametrize(
    "change", [{}, {"_absorb_q_pack_enabled": False}, {"rotary_emb": object()}]
)
def test_selected_from_the_absorb_decision_for_a_nope_layer(kernel, change):
    writer = W.select_decode_q_writer(_layer(**change))
    assert isinstance(writer, W.NopeQTail) == (not change)  # only the base layer


@pytest.mark.parametrize("case", ["ok", "no_qrep", "bf16_q", "slots", "positions"])
def test_one_launch_writes_q_out_and_cache(kernel, monkeypatch, caplog, case):
    monkeypatch.setattr(W.NopeQTail, "_logged", False)
    layer = _layer()
    md = SimpleNamespace(
        dtype_q=torch.bfloat16 if case == "bf16_q" else FP8,
        slot_mapping=torch.arange(T + 3 if case == "slots" else T),
    )
    with caplog.at_level("INFO", logger="atom"):
        for _ in range(2):
            out = W.NopeQTail().prepare(
                layer,
                q=torch.empty(T, 7),
                q_scale="scale",
                k_nope=torch.empty(T, 1, L, dtype=torch.bfloat16),
                k_rope=torch.empty(T, 1, PE, dtype=torch.bfloat16),
                positions=torch.arange(T + 1 if case == "positions" else T),
                kv_cache=torch.empty(64, L + PE, dtype=FP8),
                attn_metadata=md,
                use_qrep=case != "no_qrep",
            )
    if case != "ok":  # any other step keeps the default path
        assert out is None and not kernel.called
        return
    assert len(caplog.records) == 1  # logged once
    args, kw = kernel.call_args  # the second step's launch
    assert out.rope_cache_done and out.q_out.dtype == FP8
    assert out.q_out.shape == (T, H, L + PE) and kw == {"out": out.q_out}
    projected = layer._q_proj_and_k_up_proj.call_args.kwargs
    assert projected == {"x_scale": "scale", "group": True, "k_up_proj": False}
    q_nope, w_uk_t, _, q_scale, _, _, cache, _, k_scale, _, row, neox = args
    assert q_nope.shape == (H, T, P) and w_uk_t.data_ptr() == layer.W_K_qrep.data_ptr()
    assert cache.shape == (64, 1, L + PE) and row is layer.rotary_emb.cos_sin_row
    assert q_scale is layer._q_scale and k_scale is layer._k_scale and neox is True
    assert row.dtype == torch.bfloat16 and row.shape == (1, PE)
    assert row[0, : PE // 2].eq(1).all() and row[0, PE // 2 :].eq(0).all()
