# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The NVFP4 sparse attention writes o_proj's MXFP8 input: which layers do, what
o_proj and ``attend``'s callers get, and the bytes with one and with several local KV
heads (DP x TP1: 4 KV heads, 64 query heads a GPU). Runs on a CPU runner: aiter,
Triton and FlyDSL are stand-ins."""

import importlib
import importlib.abc
import importlib.util
import sys
from types import SimpleNamespace

import pytest
import torch

from tests.aiter_stub import _ExternalModuleLoader, atom_under_stubs

GROUP, D = 16, 128


class _FlydslFinder(importlib.abc.MetaPathFinder):
    """model.py imports the mono runner's FlyDSL kernels; serve them stand-ins."""

    def find_spec(self, fullname, path, target=None):
        if fullname == "flydsl" or fullname.startswith("flydsl."):
            return importlib.util.spec_from_loader(
                fullname, _ExternalModuleLoader(), is_package=True
            )
        return None


@pytest.fixture(scope="module")
def mods():
    finder = _FlydslFinder()
    saved = {n: m for n, m in sys.modules.items() if n.split(".")[0] == "flydsl"}
    sys.meta_path.insert(0, finder)
    try:
        with atom_under_stubs() as load:
            yield SimpleNamespace(
                model=load("atom.models.minimax_m3.model"),
                nvfp4=load("atom.model_ops.minimax_m3.sparse_attn_nvfp4"),
                base=load("atom.model_ops.base_attention"),
                load=load,
            )
    finally:
        sys.meta_path.remove(finder)
        for name in [n for n in sys.modules if n.split(".")[0] == "flydsl"]:
            sys.modules.pop(name)
        sys.modules.update(saved)


def _writes_mxfp8(mods, *, pool=True, o_proj=()):
    layout = mods.load("atom.model_ops.minimax_m3.nvfp4_pages").TOKEN_NVFP4
    attn = SimpleNamespace(impl=SimpleNamespace(kv_layout=layout if pool else None))
    o_proj = SimpleNamespace(
        **{"native_a8_group_rows": 1, "runs_bf16": False, **dict(o_proj)}
    )
    return mods.model._sparse_attention_writes_mxfp8(attn, o_proj)


def test_the_pool_writes_a_native_o_projs_input(mods):
    assert _writes_mxfp8(mods)


@pytest.mark.parametrize(
    "case",
    [
        {"pool": False},  # the fp8 KV
        {"o_proj": {"native_a8_group_rows": None}},
        {"o_proj": {"runs_bf16": True}},  # refuses a quantized input
    ],
    ids=["fp8-kv", "o_proj-not-native", "o_proj-runs-bf16"],
)
def test_every_other_layer_keeps_the_bf16_output(mods, case):
    assert not _writes_mxfp8(mods, **case)


@pytest.mark.parametrize("pool", [True, False])
def test_the_constructor_decides_it(mods, monkeypatch, pool):
    """The layer's own ``__init__``, its parts stand-ins."""
    model = mods.model
    layout = mods.load("atom.model_ops.minimax_m3.nvfp4_pages").TOKEN_NVFP4
    part = lambda *_args, **_kw: SimpleNamespace(weight=None)
    for name in ("GemmaRMSNorm", "get_rope"):
        monkeypatch.setattr(model, name, part)
    linear = lambda *_args, **_kw: torch.nn.Identity()
    monkeypatch.setattr(model, "MinimaxM3QKVParallelLinearWithIndexer", linear)
    monkeypatch.setattr(model, "_minimax_m3_cos_sin_cache", part)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(model, "indexer_cp_enabled", lambda: False)
    monkeypatch.setattr(model, "effective_layer_quant", lambda *_args: None)
    o_proj = SimpleNamespace(native_a8_group_rows=1, runs_bf16=False)
    monkeypatch.setattr(model, "RowParallelLinear", lambda *_args, **_kw: o_proj)
    impl = SimpleNamespace(kv_layout=layout if pool else None)
    attn = SimpleNamespace(impl=impl)
    monkeypatch.setattr(model, "Attention", lambda *_args, **_kw: attn)
    config = SimpleNamespace(
        hidden_size=6144,
        num_attention_heads=64,
        num_key_value_heads=4,
        head_dim=D,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        rope_theta=1e6,
        sparse_attention_config={
            "sparse_attention_freq": [1],
            "sparse_block_size": 128,
            "sparse_num_index_heads": 4,
            "sparse_index_dim": D,
            "sparse_topk_blocks": 16,
        },
    )
    layer = model.MiniMaxM3SparseAttention(config, 0, cache_config="fp8")
    assert layer.writes_mxfp8 is pool


@pytest.fixture
def layer(mods):
    """A sparse attention layer whose attention names the output it was asked for."""
    layer = mods.model.MiniMaxM3SparseAttention.__new__(
        mods.model.MiniMaxM3SparseAttention
    )
    torch.nn.Module.__init__(layer)

    class Attention:
        layer_name = "layer"

        def __call__(self, *_args, **_kw):
            return "bf16"

        def forward_mxfp8(self, *_args, **_kw):
            return "codes", "scales"

    layer.__dict__.update(
        q_size=4,
        kv_size=2,
        index_q_size=1,
        idx_head_dim=1,
        attn_qout=False,
        project_qkv=lambda x, x_scale=None: x,
        attn=Attention(),
        o_proj=lambda x, x_scale=None: (x, x_scale),
    )
    return layer


def test_o_proj_takes_the_codes_the_attention_wrote(layer):
    layer.writes_mxfp8 = True
    assert layer(None, torch.zeros(3, 10)) == ("codes", "scales")
    layer.writes_mxfp8 = False
    assert layer(None, torch.zeros(3, 10)) == ("bf16", None)


def test_attend_gives_a_caller_of_its_own_the_bf16_output(layer):
    """Sequence-parallel prefill runs o_proj itself, on ``attend``'s output."""
    layer.writes_mxfp8 = True
    assert layer.attend(None, torch.zeros(3, 10)) == "bf16"


def _mxfp8(x):
    """o_proj's group-32 MXFP8 quant of row-major BF16 rows ``[n, w]``:
    (E4M3 codes as uint8 [n, w], E8M0 scales as uint8 [n, w // 32])."""
    g = x.float().reshape(x.shape[0], -1, 32)
    m, e = torch.frexp(g.abs().amax(-1).clamp(min=1e-10) / 448.0)
    code = (torch.where(m == 0.5, e - 1, e) + 127).clamp(0, 254)
    scaled = g * torch.exp2((127 - code).float())[..., None]
    q = scaled.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.reshape(x.shape[0], -1), code.to(torch.uint8)


def _call(mods, monkeypatch, *, rows, bucket, kv_heads, mxfp8):
    """``_flydsl_attention`` against a stand-in paged decode that writes, per (row,
    kv head) sequence, what aiter writes: the MXFP8 quant of that sequence's BF16
    rows (q itself here) into the views it is handed, pad sequences inert."""
    nvfp4 = mods.nvfp4
    seen = {}

    def kernel(*args, **kw):
        seen.update(kw)
        q_view = args[1]
        out, scale = kw.get("quantized_output"), kw.get("output_scale")
        seen["q_view"], seen["out"], seen["scale"] = q_view, out, scale
        if out is None or scale.dtype == torch.float32:
            return
        n = q_view.shape[0]
        codes, scales = _mxfp8(q_view.reshape(n, -1))
        out.view(torch.uint8)[:n] = codes.view(n, GROUP, D)
        scale.view(torch.uint8)[:n] = scales
        out.view(torch.uint8)[n:] = 0
        scale.view(torch.uint8)[n:] = 127

    pa = mods.load("aiter.ops.flydsl.pa_decode")
    monkeypatch.setattr(pa, "pa_decode", lambda *a, **kw: kernel(*a, **kw))
    gluon = mods.load("aiter.ops.triton.gluon.pa_decode_gluon")
    monkeypatch.setattr(gluon, "get_recommended_splits", lambda *_a, **_k: 3)
    monkeypatch.setattr(
        mods.base,
        "_flydsl_prepare_explicit_plan",
        lambda **kw: seen.update(plan=kw) or SimpleNamespace(capacity=1),
    )
    monkeypatch.setattr(
        mods.base, "_flydsl_plan_scratch", lambda *a, **kw: (None, None, None)
    )
    sparse = mods.load("atom.model_ops.minimax_m3.sparse_attn")
    monkeypatch.setattr(sparse, "_fp8_output_plan_budget", lambda _device: 1536)
    heads = GROUP * kv_heads
    q = torch.randn(rows, heads, D, dtype=torch.bfloat16)
    pages = 4
    payload = torch.zeros(pages, kv_heads, 128, 64, dtype=torch.uint8)
    scales = torch.zeros(pages, kv_heads, 128, 8, dtype=torch.uint8)
    out = torch.full((bucket, heads * D), 0x55, dtype=torch.uint8)
    width = heads * D // 32 if mxfp8 else 1
    sdtype = torch.float8_e8m0fnu if mxfp8 else torch.float32
    out_scale = torch.full((bucket, width), 0x33, dtype=torch.uint8)
    out_scale = out_scale.view(sdtype) if mxfp8 else out_scale.float()
    seqs = rows * kv_heads
    nvfp4._flydsl_attention(
        q,
        payload,
        scales,
        payload,
        scales,
        torch.zeros(seqs, 1, dtype=torch.int32),
        torch.ones(seqs, dtype=torch.int32),
        D**-0.5,
        None,
        None,
        quantized_output=out.view(torch.float8_e4m3fn),
        output_scale=out_scale,
    )
    return SimpleNamespace(q=q, out=out, scale=out_scale, seen=seen)


@pytest.mark.parametrize("kv_heads", [1, 4])
def test_mxfp8_output_is_row_major_o_proj_input(mods, monkeypatch, kv_heads):
    """Per-(row, kv head) sequence writes through the views are bit for bit
    o_proj's own quant of the row-major ``[rows, heads * D]`` output, and the
    padded bucket rows are inert. The MXFP8 output keeps the BF16 call's plan."""
    rows, bucket = 6, 8
    r = _call(
        mods, monkeypatch, rows=rows, bucket=bucket, kv_heads=kv_heads, mxfp8=True
    )
    assert r.seen["quantized_pad_rows"] == (bucket - rows) * kv_heads
    assert r.seen["out"].shape == (bucket * kv_heads, GROUP, D)
    assert r.seen["scale"].shape == (bucket * kv_heads, GROUP * D // 32)
    assert r.seen["out"].data_ptr() == r.out.data_ptr()
    assert r.seen["scale"].data_ptr() == r.scale.data_ptr()
    plan = r.seen["plan"]  # the BF16 call's
    assert (plan["plan_partition_cap"], plan["plan_workgroup_budget"]) == (3, None)
    codes, scales = _mxfp8(r.q.reshape(rows, -1))
    assert torch.equal(r.out[:rows], codes)
    assert torch.equal(r.scale.view(torch.uint8)[:rows], scales)
    assert (r.out[rows:] == 0).all() and (r.scale.view(torch.uint8)[rows:] == 127).all()


def test_a_step_in_chunks_writes_the_same_mxfp8_bytes(mods, monkeypatch):
    """Two tokens a plan: three chunks, the last with the padded bucket's rows."""
    monkeypatch.setattr(mods.base, "_FLYDSL_PLAN_MAX_BATCH", 1)
    monkeypatch.setattr(mods.base, "_flydsl_plan_max_batch", lambda: 8)
    rows = 6
    r = _call(mods, monkeypatch, rows=rows, bucket=8, kv_heads=4, mxfp8=True)
    assert r.seen["plan"]["plan_segment"] == 2 and r.seen["quantized_pad_rows"] == 8
    codes, scales = _mxfp8(r.q.reshape(rows, -1))
    assert torch.equal(r.out[:rows], codes) and not r.out[rows:].any()
    scale = r.scale.view(torch.uint8)
    assert torch.equal(scale[:rows], scales) and (scale[rows:] == 127).all()


def test_per_token_fp8_output_still_needs_one_kv_head(mods, monkeypatch):
    """A per-token scale spans every head of a row; the model never asks for it
    with more than one kv head (``supports_output_quant``)."""
    with pytest.raises(AssertionError, match="one kv head"):
        _call(mods, monkeypatch, rows=4, bucket=4, kv_heads=4, mxfp8=False)


def test_a_per_token_fp8_output_keeps_the_fp8_paths_plan(mods, monkeypatch):
    r = _call(mods, monkeypatch, rows=4, bucket=6, kv_heads=1, mxfp8=False)
    plan = r.seen["plan"]
    assert (plan["plan_partition_cap"], plan["plan_workgroup_budget"]) == (3, 1536)
    assert r.seen["quantized_pad_rows"] == 2
