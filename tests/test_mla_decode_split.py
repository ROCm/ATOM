# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MLAAttention's decode as its public steps: ``decode_q_out`` (the q prep and
the KV-cache write), ``decode_latent`` (the MLA decode before the v-up) and
``decode`` (``decode_latent``, then the v-up), with ``forward_impl``'s decode
built from them.

Builds real MLAAttention layers against the stand-in AITER, so Pre Checkin
(no AITER) runs this file. A 12-head layer decodes at its own width; an 8-head
one pads its q heads to the kernel's width inside the q_out write."""

from types import SimpleNamespace

import pytest
import torch
from mla_decode_layers import _layer, attention_mla

FP8 = torch.float8_e4m3fn
ROWS, LORA, ROPE = 3, 512, 64
WORK_PLAN = (
    "work_meta_data",
    "work_indptr",
    "work_info_set",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)


def _recorder(calls, out=None):
    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return out

    return record


def _metadata():
    meta = SimpleNamespace(
        dtype_q=FP8,
        slot_mapping=torch.arange(ROWS),
        cu_seqlens_q=torch.arange(ROWS + 1, dtype=torch.int32),
        kv_indptr=torch.arange(ROWS + 1, dtype=torch.int32),
        kv_indices=torch.arange(ROWS, dtype=torch.int32),
        kv_last_page_lens=torch.ones(ROWS, dtype=torch.int32),
        max_seqlen_q=1,
        causal=True,
        run_sparse=False,
    )
    for name in WORK_PLAN:
        setattr(meta, name, torch.zeros(1, dtype=torch.int32))
    return meta


def _cache():
    return torch.zeros(8, LORA + ROPE, dtype=torch.uint8)


@pytest.mark.parametrize("heads", [12, 8])
def test_decode_q_out_writes_the_real_heads_of_the_kernel_width(
    native, monkeypatch, heads
):
    layer = _layer(native, num_heads=heads)
    padded = heads < 12
    assert layer._fused_q_head_pad is padded
    layer.rotary_emb = SimpleNamespace(
        cos_cache=torch.zeros(1), sin_cache=torch.zeros(1), is_neox_style=False
    )
    q, q_scale = torch.zeros(ROWS, 4), torch.ones(ROWS, 1)
    q_nope, q_rope = torch.zeros(ROWS, heads, LORA), torch.zeros(ROWS, heads, ROPE)
    k_nope, k_rope = torch.zeros(ROWS, LORA), torch.zeros(ROWS, 1, ROPE)
    positions, cache, meta = torch.arange(ROWS), _cache(), _metadata()
    projections, writes = [], []
    layer._q_proj_and_k_up_proj = _recorder(projections, (q_nope, q_rope))
    monkeypatch.setattr(
        attention_mla, "fused_qk_rope_concat_and_cache_mla", _recorder(writes)
    )

    q_out = layer.decode_q_out(q, q_scale, k_nope, k_rope, positions, cache, meta)

    width = layer.padded_num_heads if padded else heads
    assert q_out.shape == (ROWS, width, LORA + ROPE) and q_out.dtype == FP8
    assert projections == [((q,), {"x_scale": q_scale, "group": False})]
    assert len(writes) == 1
    args, kwargs = writes[0]
    assert all(a is b for a, b in zip(args[:4], (q_nope, q_rope, k_nope, k_rope)))
    assert args[4].shape == (8, 1, LORA + ROPE)
    written = args[5]
    assert written.data_ptr() == q_out.data_ptr()
    assert written.shape == (ROWS, heads, LORA + ROPE)
    assert args[6] is meta.slot_mapping and args[9] is positions
    assert kwargs["is_nope_first"] and not kwargs["compute_all_q_rope"]
    if padded:
        assert not q_out[:, heads:].float().any()


@pytest.mark.parametrize("heads", [12, 8])
def test_decode_latent_is_the_mla_decode_before_the_v_up(native, monkeypatch, heads):
    layer = _layer(native, num_heads=heads)
    width = layer.padded_num_heads if layer._fused_q_head_pad else heads
    q_out = torch.zeros(ROWS, width, LORA + ROPE, dtype=FP8)
    cache, meta = _cache(), _metadata()
    decodes = []
    monkeypatch.setattr(
        attention_mla, "mla_decode_fwd", _recorder(decodes, (None, None))
    )
    layer._v_up_proj_and_o_proj = lambda o: pytest.fail("the v-up ran")

    o = layer.decode_latent(q_out, cache, meta)

    assert o.shape == (ROWS, heads, LORA) and o.dtype == layer.dtype
    assert len(decodes) == 1
    args, kwargs = decodes[0]
    assert args[0] is q_out and args[1].shape == (8, 1, 1, LORA + ROPE)
    assert args[2].shape == (ROWS, width, LORA)
    assert o.data_ptr() == args[2].data_ptr()
    persistent = layer.decode_is_persistent()
    for name in WORK_PLAN:
        assert kwargs[name] is (getattr(meta, name) if persistent else None)
    assert kwargs["causal"] and not kwargs["return_lse"]
    assert kwargs["cp_world_size"] == 1 and kwargs["g_kv_indptr"] is None


@pytest.mark.parametrize("extension", [False, True])
def test_only_an_extension_hears_that_the_logits_are_unread(
    native, monkeypatch, extension
):
    """AITER offers a decode to a kernel provider only when told so. An extension
    brings the provider: without one the call is made as if there were none."""
    layer = _layer(native)
    decodes = []
    monkeypatch.setattr(
        attention_mla, "mla_decode_fwd", _recorder(decodes, (None, None))
    )
    loaded = {"kernels": "1.0"} if extension else {}
    monkeypatch.setattr(attention_mla, "loaded_extensions", lambda: loaded)

    q_out = torch.zeros(ROWS, 12, LORA + ROPE, dtype=FP8)
    layer.decode_latent(q_out, _cache(), _metadata())

    ((_, kwargs),) = decodes
    said = {k: v for k, v in kwargs.items() if k == "return_logits"}
    assert said == ({"return_logits": False} if extension else {})


def test_decode_is_decode_latent_then_the_v_up(native):
    layer = _layer(native)
    q_out, cache, meta = object(), object(), object()
    lat, lse, out = torch.zeros(ROWS, 12, LORA), torch.zeros(ROWS, 12), object()
    latents, vups = [], []
    layer.decode_latent = _recorder(latents, lat)
    layer._v_up_proj_and_o_proj = _recorder(vups, out)

    assert layer.decode(q_out, cache, meta) is out
    assert layer._forward_decode(q_out, cache, meta) is out
    assert vups == [((lat,), {}), ((lat,), {})]
    assert latents == [
        ((q_out, cache, meta, None), {}),
        ((q_out, cache, meta, False), {}),
    ]

    latents.clear()
    layer.decode_latent = _recorder(latents, (lat, lse))
    o, final_lse = layer._forward_decode(q_out, cache, meta, return_lse=True)
    assert latents == [((q_out, cache, meta, False), {"return_lse": True})]
    assert torch.equal(o, lat) and torch.equal(final_lse, lse) and len(vups) == 2


@pytest.mark.parametrize("dcp", [1, 2])
def test_forward_impl_decodes_from_decode_q_out(native, monkeypatch, dcp):
    layer = _layer(native)
    cache, meta = _cache(), _metadata()
    monkeypatch.setattr(
        attention_mla,
        "get_forward_context",
        lambda: SimpleNamespace(
            attn_metadata=meta,
            context=SimpleNamespace(is_prefill=False, is_dummy_run=False),
            kv_cache_data={f"layer_{layer.layer_num}": SimpleNamespace(k_cache=cache)},
        ),
    )
    q_out, out = object(), object()
    preps, local, merged = [], [], []
    layer.decode_q_out = _recorder(preps, q_out)
    layer._forward_decode = _recorder(local, out)
    layer._dcp_decode = _recorder(merged, out)
    layer.dcp_world_size = dcp
    q, k_nope, k_rope = torch.zeros(ROWS, 4), torch.zeros(ROWS, LORA), object()
    positions, q_scale = torch.arange(ROWS), object()

    assert layer.forward_impl(q, k_nope, k_rope, positions, q_scale) is out

    assert len(preps) == 1
    args, kwargs = preps[0]
    want = (q, q_scale, k_nope, k_rope, positions, cache, meta)
    assert len(args) == 7 and all(a is b for a, b in zip(args, want))
    assert kwargs == {"use_qrep": False}
    if dcp == 1:
        prepadded = {"q_prepadded": layer._fused_q_head_pad}
        assert local == [((q_out, cache, meta), prepadded)] and not merged
    else:
        assert merged == [((q_out, cache, meta, False), {})] and not local
