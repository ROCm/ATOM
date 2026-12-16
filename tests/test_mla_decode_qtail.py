# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Selection and fallbacks of the NoPE decode q tail (ATOM_MLA_DECODE_QTAIL)
and of the BF16 V up-projection's decode tile. The kernels themselves run in
tests/gpu/model_ops/test_mla_decode_qtail.py."""

import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs, stubbed_aiter

from atom.utils import envs

with stubbed_aiter(
    "aiter.ops",
    "aiter.ops.triton",
    "aiter.ops.triton.fusions",
    "aiter.ops.triton.fusions.fused_kv_cache",
    "aiter.ops.triton.utils",
    "aiter.ops.triton.utils._triton",
):
    from atom.model_ops.mla_fused import q_out_writer as W

with atom_under_stubs() as load:
    stub_attention_mla = load("atom.model_ops.attention_mla")

FP8 = torch.float8_e4m3fn
T, H, P, PE, L = 5, 96, 128, 64, 512


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("ATOM_MLA_DECODE_QTAIL", raising=False)
    assert envs.ATOM_MLA_DECODE_QTAIL is False
    monkeypatch.setenv("ATOM_MLA_DECODE_QTAIL", "1")
    assert envs.ATOM_MLA_DECODE_QTAIL is True


def test_kernel_dims():
    assert W.nope_q_tail_dims_supported(128, 64, 512)
    assert W.nope_q_tail_dims_supported(64, 32, 256)
    for dims in ((192, 64, 512), (128, 48, 512), (128, 64, 576), (128, 64, 64)):
        assert not W.nope_q_tail_dims_supported(*dims)


@pytest.fixture
def kernel(monkeypatch):
    """The kernel module as `NopeQTail.prepare` imports it, recording launches."""
    launches = []
    module = SimpleNamespace(mla_decode_qtail=lambda *a: launches.append(a))
    monkeypatch.setitem(sys.modules, "atom.model_ops.mla_fused.decode_qtail", module)
    return launches


def _layer(**over):
    nope = W.NoPositionalRotaryEmbedding
    layer = SimpleNamespace(
        rotary_emb=nope.__new__(nope),
        qrep_enabled=True,
        kv_shuffled=False,
        use_seg_mla=False,
        qk_nope_head_dim=P,
        qk_rope_head_dim=PE,
        kv_lora_rank=L,
        _fused_q_head_pad=False,
        _absorb_into_q_out=lambda kv_cache, dtype_q: True,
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
        ({"rotary_emb": object()}, False),
        ({"qrep_enabled": False}, False),
        ({"kv_shuffled": True}, False),
        ({"use_seg_mla": True}, False),
        ({"qk_nope_head_dim": 192}, False),
    ],
)
def test_selected_only_for_a_supported_nope_qrep_layer(monkeypatch, change, selected):
    monkeypatch.setenv("ATOM_MLA_DECODE_QTAIL", "1")
    monkeypatch.setenv("ATOM_MLA_KV_SHUFFLED", "0")
    writer = W.select_decode_q_writer(_layer(**change))
    assert isinstance(writer, W.NopeQTail) == selected


def test_flag_off_keeps_the_default_writer(monkeypatch):
    monkeypatch.delenv("ATOM_MLA_DECODE_QTAIL", raising=False)
    assert W.select_decode_q_writer(_layer()) is None


def _step(layer, use_qrep=True, slots=T, cache_dtype=FP8):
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
        k_nope=torch.empty(T, L, dtype=torch.bfloat16),
        k_rope=torch.empty(T, PE, dtype=torch.bfloat16),
        positions=None,
        kv_cache=torch.empty(64, 1, L + PE, dtype=cache_dtype),
        attn_metadata=md,
        use_qrep=use_qrep,
    )


def test_eligible_step_writes_q_out_and_cache_in_one_launch(kernel):
    layer = _layer()
    out = _step(layer)
    assert out.rope_cache_done and out.q_nope is None and out.q_rope is None
    assert out.q_out.shape == (T, H, L + PE) and out.q_out.dtype == FP8
    (args,) = kernel
    q_nope, q_pe, w_k, q_out, *_, slots, q_scale, k_scale = args
    assert q_nope.shape == (T, H, P) and q_pe.shape == (T, H, PE)
    assert w_k is layer.W_K_qrep and q_out is out.q_out
    assert q_scale is layer._q_scale and k_scale is layer._k_scale
    assert slots.numel() == T


@pytest.mark.parametrize(
    "case", ["no_qrep", "no_absorb", "head_pad", "bf16_cache", "slots"]
)
def test_any_other_step_keeps_the_default_path(kernel, case):
    layer = _layer(
        _absorb_into_q_out=lambda *a: case != "no_absorb",
        _fused_q_head_pad=case == "head_pad",
    )
    out = _step(
        layer,
        use_qrep=case != "no_qrep",
        slots=T + 3 if case == "slots" else T,
        cache_dtype=torch.bfloat16 if case == "bf16_cache" else FP8,
    )
    assert out is None and not kernel


@pytest.mark.parametrize(
    "rows,gfx950,tuned,expected",
    [(1, True, False, True), (128, True, False, True), (129, True, False, False)]
    + [(16, False, False, False), (16, True, True, False)],
)
def test_v_up_decode_tile(monkeypatch, rows, gfx950, tuned, expected):
    asked = []

    def config(name, m, n, k, B):
        asked.append((name, m, n, k, B))
        return {}, tuned

    monkeypatch.setattr(stub_attention_mla, "_runs_on_gfx950", lambda: gfx950)
    monkeypatch.setattr(stub_attention_mla, "get_gemm_config", config)
    x = torch.empty(H, rows, L, dtype=torch.bfloat16)
    tile = stub_attention_mla._v_up_bf16_bmm_config(x, torch.empty(H, 128, L))
    assert (tile is not None) == expected
    if expected:
        assert tile["SPLITK_BLOCK_SIZE"] == L and tile["NUM_KSPLIT"] == 1
        assert asked == [("BATCHED_GEMM-A16W16", rows, 128, L, H)]
