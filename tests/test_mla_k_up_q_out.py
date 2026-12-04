# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU regression coverage of the production K-up and decode dispatch bodies.

GPU GEMM/RoPE arithmetic is stubbed here; bit-exact GPU validation is separate.
"""

import ast
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
import torch
from test_mla_decode_min_heads import (
    _layer,
    aiter_shape,  # noqa: F401
    attention_mla,
    native,  # noqa: F401
)

from atom.model_ops.mla_fused import kup_qpe_static_reason, kup_qpe_step_reason


@pytest.fixture
def projection(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "mla_test_envs", root / "atom/utils/envs.py"
    )
    envs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(envs)
    for name in (
        "ATOM_MLA_ABSORB_BF16",
        "ATOM_MLA_ABSORB_BF16_FUSE_QOUT",
        "ATOM_MLA_KV_SHUFFLED",
    ):
        monkeypatch.setenv(name, "1")
    path = root / "atom/model_ops/attention_mla.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MLAAttention"
    )
    method_names = {"_q_proj_and_k_up_proj", "forward_impl"}
    methods = [
        n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in method_names
    ]
    helpers = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_mla_absorb_bf16_enabled"
    ]
    assert {n.name for n in methods} == method_names
    for method in methods:
        method.decorator_list = []
    namespace = {
        "torch": torch,
        "envs": envs,
        "is_rocm_aiter_fp4bmm_enabled": lambda: False,
        "qrep_for_step": lambda *args: False,
        "pcp_is_enabled": lambda: False,
        "_MLA_Q_OUT_PADDED_DIM": 16,
    }
    exec(  # noqa: S102 - checked-in production bodies, following the V-up CPU test
        compile(
            ast.fix_missing_locations(
                ast.Module(body=helpers + methods, type_ignores=[])
            ),
            str(path),
            "exec",
        ),
        namespace,
    )
    # The writer module's production body, with aiter's query stubbed.
    writer_path = root / "atom/model_ops/mla_fused/q_out_writer.py"
    writer_tree = ast.parse(writer_path.read_text(encoding="utf-8"))
    writer_body = [
        n for n in writer_tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))
    ]
    writers = {
        "torch": torch,
        "envs": envs,
        "logging": logging,
        "NamedTuple": NamedTuple,
        "q_nope_prestored_supported": lambda: True,
        "arch_info": SimpleNamespace(is_tdm_avail=lambda: False, get_arch=str),
        "kup_qpe_static_reason": kup_qpe_static_reason,
        "kup_qpe_step_reason": kup_qpe_step_reason,
    }
    exec(  # noqa: S102 - checked-in production module body
        compile(
            ast.Module(body=writer_body, type_ignores=[]), str(writer_path), "exec"
        ),
        writers,
    )
    namespace["writers"] = writers
    layer = type(
        "Projection",
        (),
        {name: namespace[name] for name in method_names},
    )()
    layer.num_heads, layer.num_kv_heads = 3, 1
    layer.qk_nope_head_dim, layer.qk_rope_head_dim, layer.kv_lora_rank = 4, 2, 8
    layer.qk_head_dim = 6
    layer.qrep_enabled = False
    layer.dcp_prefill_qrep = False
    layer.W_K = (torch.arange(3 * 8 * 4) % 3).reshape(3, 8, 4).to(torch.bfloat16)
    layer.W_K_scale = None
    layer.q_proj = lambda x, scale=None: x
    layer.layer_num = 0
    layer.kv_format = None
    layer.kv_shuffled = envs.ATOM_MLA_KV_SHUFFLED
    layer._decode_q_writer = writers["select_decode_q_writer"](layer)
    layer.use_seg_mla = layer._fused_q_head_pad = False
    layer.dcp_world_size, layer.padded_num_heads = 1, 4
    layer.is_sparse_mla = False
    layer._k_scale, layer._q_scale = torch.tensor(0.5), torch.tensor(2.0)
    layer.rotary_emb = SimpleNamespace(
        cos_cache=None, sin_cache=None, is_neox_style=True
    )
    layer._shuffled_kv_view = lambda cache: cache
    layer._seg_kv_cache_view = lambda cache: cache
    for name in (
        "_forward_decode",
        "_dcp_decode",
        "_forward_prefill_mla",
        "_dcp_sparse_prefill",
    ):
        setattr(layer, name, lambda q, *args, **kwargs: q)
    seen = {}

    def bmm(q, weights, *, YQ=None):
        seen["YQ"] = YQ
        out = torch.bmm(q.float(), weights.float().transpose(1, 2)).to(torch.bfloat16)
        if YQ is None:
            return out
        YQ.copy_(out)
        return YQ

    namespace["_aiter_triton_bf16_bmm"] = bmm
    return layer, namespace, seen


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
    # Chosen once at init; forward does not decide it again.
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


def test_init_binds_the_selected_writer(native, monkeypatch):  # noqa: F811
    writer = object()
    monkeypatch.setattr(attention_mla, "select_decode_q_writer", lambda layer: writer)
    assert _layer(native)._decode_q_writer is writer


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
        slot_mapping=torch.arange(tokens), dtype_q=torch.bfloat16, run_sparse=True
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
    layer._forward_decode = lambda *args: args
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
