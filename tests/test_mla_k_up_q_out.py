# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU regression coverage of the production K-up and decode dispatch bodies.

GPU GEMM/RoPE arithmetic is stubbed here; bit-exact GPU validation is separate.
"""

from types import SimpleNamespace

import pytest
import torch
from mla_decode_layers import _layer, attention_mla


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_bf16_k_up_writes_strided_q_nope_slice_without_touching_rope(projection, dtype):
    layer, _, seen = projection
    tokens = 5
    x = (torch.arange(tokens * 3 * 6) % 7).reshape(tokens, -1).to(torch.bfloat16)
    # Nonzero storage offset plus a RoPE tail expose incorrect contiguous stores.
    backing = torch.full((tokens, 3, 12), 3.0, dtype=dtype)
    out = backing[..., 1:9]
    result, rope = layer._q_proj_and_k_up_proj(x, q_nope_out=out)
    assert result is out
    yq = seen["YQ"]
    assert yq.shape == (3, tokens, 8)
    assert yq.stride() == (12, 36, 1)
    assert yq.data_ptr() == out.data_ptr()
    expected = torch.einsum(
        "tnp,nlp->tnl", x.reshape(tokens, 3, 6)[..., :4].float(), layer.W_K.float()
    )
    assert torch.equal(result.float(), expected.to(torch.bfloat16).to(dtype).float())
    assert torch.all(backing[..., 0].float() == 3)
    assert torch.all(backing[..., 9:].float() == 3)
    assert torch.equal(rope, x.reshape(tokens, 3, 6)[..., 4:])


@pytest.mark.parametrize("noncontiguous", [False, True])
def test_default_bf16_k_up_keeps_mains_transposed_output(projection, noncontiguous):
    layer, _, seen = projection
    tokens = 5
    x = (torch.arange(tokens * 36) % 7).reshape(tokens, 36).to(torch.bfloat16)
    x = x[:, ::2] if noncontiguous else x[:, :18].contiguous()
    result, rope = layer._q_proj_and_k_up_proj(x)
    # Main's expression: no YQ, the (N,B,L) result viewed as (B,N,L).
    assert seen["YQ"] is None
    assert result.shape == (tokens, 3, 8) and result.dtype == torch.bfloat16
    assert result.stride() == (8, tokens * 8, 1)
    expected = torch.einsum(
        "tnp,nlp->tnl", x.reshape(tokens, 3, 6)[..., :4].float(), layer.W_K.float()
    )
    assert torch.equal(result, expected.to(torch.bfloat16))
    assert torch.equal(rope, x.reshape(tokens, 3, 6)[..., 4:])


@pytest.mark.parametrize(
    "case",
    [
        "on",
        "small",
        "unsupported",
        "unshuffled",
        "fp4",
        "prefill",
        "slots",
        "empty_cache",
    ],
)
def test_forward_selects_prestored_only_for_supported_decode(
    projection, monkeypatch, case
):
    layer, namespace, seen = projection
    tokens = 63 if case == "small" else 64
    if case == "fp4":
        monkeypatch.setenv("ATOM_USE_TRITON_MXFP4_BMM", "1")
    writers = namespace["writers"]
    # aiter's q_nope_prestored_supported() says no on gfx942/950.
    writers["q_nope_prestored_supported"] = lambda: case != "unsupported"
    # Shuffled KV already rules out segmented MLA, head padding and DCP>1.
    layer.kv_shuffled = case not in ("unshuffled", "prefill")
    layer._decode_q_writer = writers["select_decode_q_writer"](layer)
    # Chosen once after the weights load; forward does not decide it again.
    writers["select_decode_q_writer"] = lambda layer: pytest.fail("chosen twice")

    # Observe the real dispatch independently from projection arithmetic.
    def project(x, **kwargs):
        out = kwargs.get("q_nope_out")
        seen["projection_kwargs"] = kwargs
        seen["destination"] = out
        if out is None:
            out = torch.ones(tokens, 3, 8, dtype=torch.bfloat16)
        else:
            out.fill_(1)
        seen["projected"] = (out, torch.ones(tokens, 3, 2, dtype=torch.bfloat16))
        return seen["projected"]

    layer._q_proj_and_k_up_proj = project

    def rope(*args, **kwargs):
        seen["rope_args"], seen["rope_kwargs"] = args, kwargs

    namespace.update(
        {
            name: rope
            for name in (
                "triton_fused_qk_rope_cat_and_cache_mla",
                "fused_qk_rope_concat_and_cache_mla",
                "fused_qk_rope_concat_and_cache_mla_seg",
            )
        }
    )
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(tokens + (case == "slots")),
        dtype_q=torch.bfloat16,
        run_sparse=True,
    )
    context = SimpleNamespace(is_prefill=case == "prefill", is_dummy_run=False)
    layer.is_sparse_mla = case == "prefill"
    cache = torch.empty(0) if case == "empty_cache" else torch.empty(tokens, 1, 10)
    namespace["get_forward_context"] = lambda: SimpleNamespace(
        attn_metadata=metadata,
        context=context,
        kv_cache_data={"layer_0": SimpleNamespace(k_cache=cache)},
    )
    x = torch.zeros(tokens, 18, dtype=torch.bfloat16)
    result = layer.forward_impl(x, torch.zeros(tokens, 8), torch.zeros(tokens, 1, 2))
    if case == "on":
        assert seen["destination"] is not None
        assert seen["destination"].stride() == (30, 10, 1)
        assert result.data_ptr() == seen["destination"].data_ptr()
        assert seen["rope_kwargs"]["q_nope_prestored"] is True
        # The RoPE/cache kernel gets the projections and writes the writer's q_out.
        q_nope, q_rope = seen["projected"]
        assert seen["rope_args"][0] is q_nope and seen["rope_args"][1] is q_rope
        assert seen["rope_kwargs"]["q_out"].data_ptr() == seen["destination"].data_ptr()
    else:
        assert seen["destination"] is None
        assert seen.get("rope_kwargs", {}).get("q_nope_prestored") is not True
        assert "q_nope_out" not in seen["projection_kwargs"]


@pytest.mark.parametrize("nope", [False, True])
def test_k31_kvbq_prefill_writes_the_fp8_k_up_into_q_out(projection, nope):
    """ATOM_K31_KERN=...,kvbq: the K-up kernel stores q_out[..., :kv_lora_rank]
    after the rope op (which reads a stand-in q_nope); on a NoPE model it also
    stores the rope half, and k goes through the plain cache writer instead."""
    layer, namespace, seen = projection
    tokens = 64
    layer.kv_shuffled = False
    layer.W_K_scale = torch.tensor([0.5])
    layer.one_scale = layer._q_scale
    if nope:
        layer.rotary_emb = namespace["NoPositionalRotaryEmbedding"]()
    order = []

    def rope(*args, **kwargs):
        order.append("rope")
        seen["rope_args"] = args

    def kup(q_nope, w, ws, q_out, q_pe=None):
        order.append("k_up")
        seen["kup"] = (q_nope, w, ws, q_out, q_pe)

    layer._write_kv = lambda cache, k_nope, k_rope, slots: order.append("kv")
    namespace.update(
        _k31_kern=SimpleNamespace(kvbq=True, kup=kup),
        dtypes=SimpleNamespace(fp8=torch.float8_e4m3fn),
        fused_qk_rope_concat_and_cache_mla=rope,
    )
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(tokens), dtype_q=torch.float8_e4m3fn, run_sparse=True
    )
    layer.is_sparse_mla = True
    namespace["get_forward_context"] = lambda: SimpleNamespace(
        attn_metadata=metadata,
        context=SimpleNamespace(is_prefill=True, is_dummy_run=False),
        kv_cache_data={"layer_0": SimpleNamespace(k_cache=torch.empty(tokens, 1, 10))},
    )
    x = torch.zeros(tokens, 18, dtype=torch.bfloat16)
    q_out = layer.forward_impl(x, torch.zeros(tokens, 8), torch.zeros(tokens, 1, 2))
    q_nope, w, ws, out, q_pe = seen["kup"]
    assert (
        w is layer.W_K and ws is layer.W_K_scale and out.data_ptr() == q_out.data_ptr()
    )
    assert q_nope.shape == (tokens, 3, 4) and out.shape == (tokens, 3, 10)
    if nope:
        assert order == ["kv", "k_up"] and q_pe.shape == (tokens, 3, 2)
    else:
        assert order == ["rope", "k_up"] and q_pe is None
        assert seen["rope_args"][0].stride() == (0, 0, 1)  # the stand-in


def test_registered_absorb_flags_defaults_and_overrides(projection, monkeypatch):
    layer, namespace, _ = projection
    select = namespace["writers"]["select_decode_q_writer"]
    monkeypatch.delenv("ATOM_MLA_ABSORB_BF16")
    monkeypatch.delenv("ATOM_MLA_ABSORB_BF16_FUSE_QOUT")
    assert namespace["_mla_absorb_bf16_enabled"]() is False  # default off
    monkeypatch.setenv("ATOM_MLA_ABSORB_BF16", "1")
    assert namespace["_mla_absorb_bf16_enabled"]() is True
    assert select(layer) is None  # FUSE_QOUT defaults off
    monkeypatch.setenv("ATOM_MLA_ABSORB_BF16_FUSE_QOUT", "1")
    assert select(layer) is not None
    monkeypatch.setenv("ATOM_MLA_ABSORB_BF16", "0")
    assert select(layer) is None  # no BF16 absorb: W_K keeps its scale


def test_weight_load_binds_the_selected_writer(native, monkeypatch):
    """Chosen after the weights load, from the absorb decision, not at init."""
    writer = object()
    seen = []

    def select(layer):
        seen.append(layer._absorb_q_pack_enabled)
        return writer

    monkeypatch.setattr(attention_mla, "select_decode_q_writer", select)
    layer = _layer(native)
    assert layer._decode_q_writer is None and not seen
    layer._configure_dcp_prefill_routes()
    assert layer._decode_q_writer is writer and seen == [False]


def test_prestored_prepare_passes_scale_group_and_q_dtype(projection):
    layer, namespace, _ = projection
    tokens, seen = 64, {}

    def project(x, **kwargs):
        seen.update(kwargs, x=x)
        return kwargs["q_nope_out"], torch.zeros(tokens, 3, 2)

    layer._q_proj_and_k_up_proj = project
    q, q_scale, group = torch.zeros(tokens, 18), torch.ones(tokens, 1), object()
    pre = namespace["writers"]["PrestoredQOut"]().prepare(
        layer,
        q=q,
        q_scale=q_scale,
        k_nope=None,
        k_rope=None,
        positions=None,
        kv_cache=torch.empty(tokens, 1, 10),
        attn_metadata=SimpleNamespace(
            slot_mapping=torch.arange(tokens), dtype_q=torch.float8_e4m3fn
        ),
        use_qrep=group,
    )
    assert pre.q_out.shape == (tokens, 3, 10)
    assert pre.q_out.dtype == torch.float8_e4m3fn and not pre.rope_cache_done
    assert seen["x"] is q and seen["x_scale"] is q_scale and seen["group"] is group
    assert seen["q_nope_out"].data_ptr() == pre.q_out.data_ptr()
    assert seen["q_nope_out"].shape == (tokens, 3, 8)


def test_a_writer_that_wrote_rope_and_cache_goes_to_the_decode_tail(projection):
    """forward_impl hands the writer each step tensor; one reporting
    `rope_cache_done` skips the projection and the
    RoPE/cache call: its q_out goes to `_forward_decode`."""
    layer, namespace, seen = projection
    tokens = 64
    q_out = torch.empty(tokens, 3, 10)
    decode_q = namespace["writers"]["DecodeQ"]

    class Done:
        def prepare(self, layer, **kwargs):
            seen["writer_kwargs"] = kwargs
            return decode_q(None, None, q_out, rope_cache_done=True)

    layer._decode_q_writer = Done()
    layer._q_proj_and_k_up_proj = lambda *a, **k: pytest.fail("projected")
    for name in (
        "triton_fused_qk_rope_cat_and_cache_mla",
        "fused_qk_rope_concat_and_cache_mla",
        "fused_qk_rope_concat_and_cache_mla_seg",
    ):
        namespace[name] = lambda *a, **k: pytest.fail("rope/cache ran")
    metadata = SimpleNamespace(
        slot_mapping=torch.arange(tokens),
        dtype_q=torch.bfloat16,
        run_sparse=True,
    )
    cache = torch.empty(tokens, 1, 10)
    namespace["get_forward_context"] = lambda: SimpleNamespace(
        attn_metadata=metadata,
        context=SimpleNamespace(is_prefill=False, is_dummy_run=False),
        kv_cache_data={"layer_0": SimpleNamespace(k_cache=cache)},
    )
    # DCP query replication on: the writer must get the step's verdict.
    namespace["qrep_for_step"] = lambda *args: True
    x = torch.zeros(tokens, 18, dtype=torch.bfloat16)
    k_nope, k_rope = torch.zeros(tokens, 8), torch.zeros(tokens, 1, 2)
    positions, q_scale = torch.arange(tokens), torch.ones(tokens, 1)
    layer._forward_decode = lambda *args, **kwargs: args
    result = layer.forward_impl(x, k_nope, k_rope, positions, q_scale)
    assert len(result) == 3
    assert result[0] is q_out and result[1] is cache and result[2] is metadata
    expected = {
        "q": x,
        "q_scale": q_scale,
        "k_nope": k_nope,
        "k_rope": k_rope,
        "positions": positions,
        "kv_cache": cache,
        "attn_metadata": metadata,
        "use_qrep": True,
    }
    kwargs = seen["writer_kwargs"]
    assert kwargs.keys() == expected.keys()
    for name, value in expected.items():
        assert kwargs[name] is value, name
