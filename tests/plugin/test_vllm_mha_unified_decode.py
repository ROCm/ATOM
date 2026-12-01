# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Unit tests for vLLM MHA bridge unified_attention decode fallback (RDNA4 / non-gluon)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

try:  # `importorskip` only catches ImportError, and vLLM's platform probe
    import vllm  # noqa: F401  # raises RuntimeError on a host with no GPU.
except (ImportError, RuntimeError) as exc:
    pytest.skip(f"vLLM is not importable here: {exc}", allow_module_level=True)

from atom.plugin.vllm.attention import layer_mha


def _make_layer(
    *,
    num_heads: int = 16,
    num_kv_heads: int = 4,
    head_dim: int = 256,
    kv_cache_dtype: str = "bf16",
    sliding_window: int = -1,
    sinks: torch.Tensor | None = None,
    alibi_slopes: torch.Tensor | None = None,
    use_triton_attn: bool = False,
    model_type: str = "qwen3_5",
) -> layer_mha.AttentionForVllmMHA:
    layer = object.__new__(layer_mha.AttentionForVllmMHA)
    layer.layer_num = 0
    layer.num_heads = num_heads
    layer.num_kv_heads = num_kv_heads
    layer.head_dim = head_dim
    layer.head_size = head_dim
    layer.scale = head_dim**-0.5
    layer.kv_cache_dtype = kv_cache_dtype
    layer.kv_scale = torch.tensor(1.0, dtype=torch.float32)
    layer.sliding_window = sliding_window
    layer.sinks = sinks
    layer.alibi_slopes = alibi_slopes
    layer.use_triton_attn = use_triton_attn
    layer.model_type = model_type
    return layer


def _make_metadata(
    num_decodes: int = 4,
    max_query_len: int = 1,
    max_seq_len: int = 1024,
    total_reqs: int = 6,
) -> SimpleNamespace:
    return SimpleNamespace(
        seq_lens=torch.full((total_reqs,), max_seq_len, dtype=torch.int32),
        block_table=torch.zeros((total_reqs, 16), dtype=torch.int32),
        decode_metadata=SimpleNamespace(
            max_query_len=max_query_len,
            max_seq_len=max_seq_len,
            query_start_loc=torch.arange(
                0, (num_decodes + 1) * max_query_len, max_query_len, dtype=torch.int32
            ),
        ),
    )


def test_dispatch_routes_non_gluon_arch_to_unified(monkeypatch):
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", False)
    layer = _make_layer()

    assert layer._dispatch_decode_backend(num_decodes=16, max_qlen=1) == (
        layer.paged_attention_unified
    )
    assert layer._dispatch_decode_backend(num_decodes=4, max_qlen=4) == (
        layer.paged_attention_unified
    )


def test_dispatch_routes_over_gluon_limit_to_unified(monkeypatch):
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: True)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", False)
    monkeypatch.setattr(
        layer_mha, "gluon_decode_over_limit", lambda max_qlen, nh, nkv: True
    )
    layer = _make_layer()

    assert layer._dispatch_decode_backend(num_decodes=4, max_qlen=8) == (
        layer.paged_attention_unified
    )


def test_dispatch_routes_env_override_to_unified(monkeypatch):
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: True)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", True)
    layer = _make_layer()

    assert layer._dispatch_decode_backend(num_decodes=4, max_qlen=1) == (
        layer.paged_attention_unified
    )


def test_dispatch_preserves_gluon_and_asm_on_supported_arch(monkeypatch):
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: True)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", False)
    monkeypatch.setattr(
        layer_mha, "gluon_decode_over_limit", lambda max_qlen, nh, nkv: False
    )

    triton_layer = _make_layer(use_triton_attn=True)
    assert triton_layer._dispatch_decode_backend(num_decodes=4, max_qlen=1) == (
        triton_layer.paged_attention_triton
    )

    asm_layer = _make_layer(use_triton_attn=False, model_type="qwen3_5")
    assert asm_layer._dispatch_decode_backend(num_decodes=4, max_qlen=1) == (
        asm_layer.paged_attention_asm
    )


@pytest.mark.parametrize(
    ("kv_cache_dtype", "sliding_window", "expected_window"),
    [
        ("bf16", -1, (-1, -1)),
        ("fp8", 128, (127, 0)),
    ],
)
def test_paged_attention_unified_wires_shuffled_kv_and_slices(
    monkeypatch, kv_cache_dtype, sliding_window, expected_window
):
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", False)
    monkeypatch.setattr(layer_mha, "flydsl_decode_seqs", lambda **kw: None)

    captured = {}

    def fake_unified_attention(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(layer_mha, "unified_attention", fake_unified_attention)

    sinks = torch.zeros(16)
    layer = _make_layer(
        kv_cache_dtype=kv_cache_dtype,
        sliding_window=sliding_window,
        sinks=sinks,
    )
    num_decodes = 4
    q = torch.empty((num_decodes, 16, 256), dtype=torch.bfloat16)
    k_cache = torch.empty((8, 4, 32, 64, 8), dtype=torch.bfloat16)
    v_cache = torch.empty((8, 4, 8, 256, 8), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    meta = _make_metadata(num_decodes=num_decodes, total_reqs=6)
    k_scale = (
        torch.tensor(0.5, dtype=torch.float32) if kv_cache_dtype == "fp8" else None
    )
    v_scale = (
        torch.tensor(0.25, dtype=torch.float32) if kv_cache_dtype == "fp8" else None
    )

    ret = layer.paged_attention_unified(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scale=k_scale,
        v_scale=v_scale,
        num_decodes=num_decodes,
        out=out,
        attn_metadata=meta,
    )

    assert ret is out
    assert captured["q"] is q
    assert captured["k"] is k_cache
    assert captured["v"] is v_cache
    assert captured["out"] is out
    assert captured["cu_seqlens_q"] is meta.decode_metadata.query_start_loc
    assert captured["seqused_k"].shape == (num_decodes,)
    assert captured["block_table"].shape == (num_decodes, 16)
    assert captured["max_seqlen_q"] == 1
    assert captured["max_seqlen_k"] == 1024
    assert captured["window_size"] == expected_window
    assert captured["sinks"] is sinks
    assert captured["shuffled_kv_cache"] is True
    assert captured["k_descale"] is k_scale
    assert captured["v_descale"] is v_scale


def test_paged_attention_unified_rejects_per_token_fp8_scales(monkeypatch):
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", False)
    monkeypatch.setattr(layer_mha, "flydsl_decode_seqs", lambda **kw: None)

    layer = _make_layer(kv_cache_dtype="fp8")
    q = torch.empty((4, 16, 256), dtype=torch.bfloat16)
    k_cache = torch.empty((8, 4, 16, 64, 16), dtype=torch.bfloat16)
    v_cache = torch.empty((8, 4, 4, 256, 16), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    meta = _make_metadata(num_decodes=4)
    per_token_scale = torch.ones((8, 4, 64), dtype=torch.float32)

    with pytest.raises(NotImplementedError, match="per-token"):
        layer.paged_attention_unified(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k_scale=per_token_scale,
            v_scale=per_token_scale,
            num_decodes=4,
            out=out,
            attn_metadata=meta,
        )


def test_paged_attention_unified_delegates_to_flydsl_when_accepted(monkeypatch):
    monkeypatch.setattr(layer_mha, "pa_decode_gluon_supports_arch", lambda: False)
    monkeypatch.setattr(layer_mha.envs, "ATOM_USE_UNIFIED_ATTN", False)
    monkeypatch.setattr(layer_mha, "flydsl_decode_seqs", lambda **kw: 4)

    layer = _make_layer(kv_cache_dtype="fp8")
    delegated = {}

    def fake_triton(**kwargs):
        delegated.update(kwargs)
        return "flydsl_ok"

    layer.paged_attention_triton = fake_triton
    q = torch.empty((4, 16, 256), dtype=torch.bfloat16)
    k_cache = torch.empty((8, 4, 16, 64, 16), dtype=torch.bfloat16)
    v_cache = torch.empty((8, 4, 4, 256, 16), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    meta = _make_metadata(num_decodes=4)

    res = layer.paged_attention_unified(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        k_scale=None,
        v_scale=None,
        num_decodes=4,
        out=out,
        attn_metadata=meta,
    )
    assert res == "flydsl_ok"
    assert delegated["num_decodes"] == 4
    assert delegated["out"] is out
