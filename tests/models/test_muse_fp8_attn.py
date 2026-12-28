# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU smoke coverage for the Muse gfx950 FP8 attention stack.

Imports every module of the stack against the AITER/Triton stand-ins on a CPU
host (the real kernels on a GPU host) and pins the pure-Python dispatch
helpers: the FP8 projection row window and the launcher-config hooks of the
sliding-window verify reduce and the draft KV split.
"""

import functools
import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

MODULES = {
    "muse_fixed_fp8": "atom.models.muse_spark.fixed_fp8",
    "muse_flydsl_attn": "atom.models.muse_spark.flydsl_attn",
    "muse_gluon": "atom.models.muse_spark.gluon",
    "muse_triton": "atom.models.muse_spark.triton",
    "muse_balanced_attn": "atom.models.muse_spark.balanced_attn",
    "muse_qkvg": "atom.models.muse_spark.qkvg",
    "muse_k1_store": "atom.models.muse_spark.k1_store",
    "muse_attn_reduce_tune": "atom.models.muse_spark.attn_reduce_tune",
    "muse_attn_split_tune": "atom.models.muse_spark.attn_split_tune",
}


@pytest.fixture(scope="module")
def stack():
    with atom_without_aiter() as load:
        # The stand-in serves `aiter.ops.triton.utils.types.e4m3_dtype` as a
        # mock; the kernels size `torch.finfo` from it at import time.
        types = importlib.import_module("aiter.ops.triton.utils.types")
        if str(getattr(types, "__file__", "")).startswith("<test stub"):
            types.e4m3_dtype = torch.float8_e4m3fn
        yield {name: load(path) for name, path in MODULES.items()}


def test_stack_imports_with_expected_entry_points(stack):
    fixed = stack["muse_fixed_fp8"]
    for attr in (
        "MuseFixedFp8Attention",
        "MuseUnitScaleLayout",
        "MuseSwaUnitScaleLayout",
        "encode_rows",
        "encode_rows_packed",
        "Fp8Rows",
        "qkvg_rows_gemm",
        "fp8_projection_applies",
        "install_gfx950_fp8_tail_mask",
    ):
        assert hasattr(fixed, attr)
    assert hasattr(stack["muse_gluon"], "_unified_attention_gluon_kernel")
    assert hasattr(stack["muse_triton"], "kernel_unified_attention")
    assert hasattr(stack["muse_balanced_attn"], "balanced_verify_attention")
    assert hasattr(stack["muse_qkvg"], "muse_qkvg_project")
    assert hasattr(stack["muse_k1_store"], "prologue_store")
    assert hasattr(stack["muse_attn_reduce_tune"], "install_muse_reduce_tune")
    assert hasattr(stack["muse_attn_split_tune"], "install_muse_draft_split")
    fly = stack["muse_flydsl_attn"]
    for attr in (
        "MUSE_ATTN_BACKEND_DEFAULT",
        "normalize_attn_backend",
        "load_flydsl_entry",
        "flydsl_supports",
        "flydsl_decline_reason",
        "run_flydsl_attention",
        "log_attention_routes",
        "FlydslDeclined",
    ):
        assert hasattr(fly, attr)


def test_fp8_projection_window(stack):
    applies = stack["muse_fixed_fp8"].fp8_projection_applies
    assert not applies(32, is_prefill=False)
    assert applies(33, is_prefill=False)
    assert applies(128, is_prefill=False)
    assert not applies(129, is_prefill=False)
    assert not applies(64, is_prefill=True)


def test_qkvg_fake_shape(stack):
    fake = stack["muse_qkvg"]._muse_qkvg_project_fake
    x = torch.empty((40, 256), dtype=torch.bfloat16)
    weight = torch.empty((4608, 256), dtype=torch.bfloat16)
    weight_fp8 = torch.empty((4608, 256), dtype=torch.float8_e4m3fn)
    weight_scale = torch.empty((4608, 1), dtype=torch.float32)
    out = fake(x, weight, weight_fp8, weight_scale)
    assert out.shape == (40, 4608)
    assert out.dtype == x.dtype


def test_reduce_tune_hook_guards_swa_verify(stack):
    tune = stack["muse_attn_reduce_tune"]

    def base(name, params, backend="triton", arch=None):
        return {"num_warps": 4}

    bindings = {"get_unified_attention_config": base}
    tune.install_muse_reduce_tune(bindings)
    wrapped = bindings["get_unified_attention_config"]
    assert wrapped is not base and wrapped._inner is base
    assert wrapped._muse_reduce_tune is True

    swa_verify = SimpleNamespace(
        sliding_window=2048,
        all_decode=False,
        max_seqlen_q=8,
        head_size=64,
        num_kv_heads=4,
        shuffled_kv_cache=True,
        num_seqs=8,
    )
    assert wrapped("reduce", swa_verify, backend="triton")["num_warps"] == 1

    other = SimpleNamespace(
        sliding_window=2048,
        all_decode=False,
        max_seqlen_q=8,
        head_size=128,
        num_kv_heads=4,
        shuffled_kv_cache=True,
        num_seqs=8,
    )
    assert wrapped("reduce", other, backend="triton")["num_warps"] == 4

    # Idempotent: a second install keeps the first wrapper.
    tune.install_muse_reduce_tune(bindings)
    assert bindings["get_unified_attention_config"] is wrapped


def test_draft_split_hook_uses_batch_tiers(stack):
    split = stack["muse_attn_split_tune"]

    def base(name, params, backend="triton", arch=None):
        if name == "kv_split":
            return {
                "TILE_SIZE": 64,
                "NUM_SEGMENTS": 8,
                "MFMA_DIM": 32,
                "NUM_BUFFERS": 4,
                "waves_per_eu": 4,
            }
        return {"MFMA_DIM": 32, "NUM_BUFFERS": 4, "waves_per_eu": 4}

    bindings = {"get_unified_attention_config": base}
    split.install_muse_draft_split(bindings)
    wrapped = bindings["get_unified_attention_config"]
    assert wrapped._muse_draft_split is True

    def draft_params(num_seqs):
        return SimpleNamespace(
            all_decode=True,
            max_seqlen_q=1,
            sliding_window=2048,
            head_size=128,
            q_dtype=torch.bfloat16,
            kv_cache_dtype=torch.bfloat16,
            shuffled_kv_cache=False,
            num_seqs=num_seqs,
            max_seqlen_k=2048,
            block_size=64,
        )

    assert wrapped("kv_split", draft_params(3), backend="gluon")["NUM_SEGMENTS"] == 16
    assert wrapped("kv_split", draft_params(10), backend="gluon")["NUM_SEGMENTS"] == 8
    assert wrapped("kv_split", draft_params(28), backend="gluon")["NUM_SEGMENTS"] == 4
    attn_3d = wrapped("attn_3d", draft_params(10), backend="gluon")
    assert attn_3d["MFMA_DIM"] == 16
    assert attn_3d["NUM_BUFFERS"] == 2
    assert attn_3d["waves_per_eu"] == 2

    # Non-draft calls pass through unchanged.
    verify = SimpleNamespace(
        all_decode=False,
        max_seqlen_q=8,
        sliding_window=2048,
        head_size=64,
        q_dtype=torch.float8_e4m3fn,
        kv_cache_dtype=torch.float8_e4m3fn,
        shuffled_kv_cache=True,
        num_seqs=10,
        max_seqlen_k=4096,
        block_size=64,
    )
    assert wrapped("kv_split", verify, backend="gluon")["NUM_SEGMENTS"] == 8


def test_install_hook_patches_main_driver_kernels(stack, monkeypatch):
    """The hook binds the Muse kernels over the latest-main driver globals
    (`_unified_attention_kernel_gfx950`, `kernel_unified_attention`) and wraps
    the driver's config loader for the Muse verify / draft tuning."""
    import sys
    import types

    fixed = stack["muse_fixed_fp8"]
    fake = types.ModuleType("aiter.ops.triton.unified_attention")
    fake.unified_attention = types.FunctionType(
        (lambda: None).__code__, fake.__dict__, "unified_attention"
    )

    def base_config(name, params, backend="triton", arch=None):
        return {}

    bindings = fake.unified_attention.__globals__
    bindings["get_unified_attention_config"] = base_config
    bindings["_unified_attention_kernel_gfx950"] = object()
    bindings["kernel_unified_attention"] = object()

    monkeypatch.setitem(sys.modules, "aiter.ops.triton.unified_attention", fake)
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.attention.unified_attention", fake
    )
    pkg = sys.modules.get("aiter.ops.triton")
    if pkg is not None:
        monkeypatch.setattr(pkg, "unified_attention", fake, raising=False)
    attn_pkg = sys.modules.get("aiter.ops.triton.attention")
    if attn_pkg is not None:
        monkeypatch.setattr(attn_pkg, "unified_attention", fake, raising=False)

    monkeypatch.setattr(fixed, "_tail_mask_installed", False)
    fixed.install_gfx950_fp8_tail_mask()

    assert (
        bindings["_unified_attention_kernel_gfx950"]
        is stack["muse_gluon"]._unified_attention_gluon_kernel
    )
    assert (
        bindings["kernel_unified_attention"]
        is stack["muse_triton"].kernel_unified_attention
    )
    config_fn = bindings["get_unified_attention_config"]
    assert getattr(config_fn, "_muse_draft_split", False) is True
    assert getattr(config_fn._inner, "_muse_reduce_tune", False) is True
    assert getattr(config_fn._inner._inner, "_muse_long_ctx_split", False) is True


def test_balanced_verify_builds_latest_main_ua_params(stack, monkeypatch):
    """`balanced_verify_attention` constructs the latest-main `_UAParams`
    (including its required `bidirectional_query_block` field) before the
    gfx950 gluon support gate; a missing field was a hard TypeError."""
    import sys
    import types

    import torch

    balanced = stack["muse_balanced_attn"]
    fake = types.ModuleType("aiter.ops.triton.attention.unified_attention")
    fake.unified_attention = types.FunctionType(
        (lambda: None).__code__, fake.__dict__, "unified_attention"
    )
    gl_ = fake.unified_attention.__globals__

    required = {
        "q",
        "k",
        "v",
        "out",
        "cu_seqlens_q",
        "seqused_k",
        "block_table",
        "softmax_scale",
        "softcap",
        "causal",
        "sliding_window",
        "max_seqlen_q",
        "max_seqlen_k",
        "num_tokens",
        "num_query_heads",
        "num_kv_heads",
        "num_queries_per_kv",
        "head_size",
        "head_size_v",
        "num_seqs",
        "total_num_q_blocks",
        "num_2d_prgms",
        "num_blocks",
        "block_size",
        "k_width",
        "scale_k_width",
        "block_scales_size",
        "q_dtype",
        "kv_cache_dtype",
        "v_cache_dtype",
        "all_decode",
        "spec_decode",
        "shuffled_kv_cache",
        "use_alibi_slopes",
        "use_qq_bias",
        "bidirectional_query_block",
        "num_sms",
        "target_num_prgms",
    }
    optional = {
        "attn_work",
        "sinks",
        "alibi_slopes",
        "qq_bias",
        "q_scales",
        "q_descale",
        "k_descale",
        "v_descale",
        "output_scale",
        "skip_reduce",
        "force_fp8_pv_on_fp4_kv_cache",
        "deterministic",
    }
    captured = {}

    class FakeUAParams:
        def __init__(self, **kwargs):
            missing = required - kwargs.keys()
            unknown = kwargs.keys() - (required | optional)
            assert not missing, f"missing _UAParams fields: {sorted(missing)}"
            assert not unknown, f"unknown _UAParams fields: {sorted(unknown)}"
            captured.update(kwargs)

    fake.DEVICE_ARCH = "gfx950"
    fake._UAParams = FakeUAParams
    fake.get_num_sms = lambda: 256
    gl_["get_unified_attention_config"] = lambda name, params, backend="triton": {}
    gl_["_gfx950_gluon_supported"] = lambda params: False  # stop before launch
    gl_["_gfx950_split_params"] = lambda params: params

    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.attention.unified_attention", fake
    )
    attn_pkg = sys.modules.get("aiter.ops.triton.attention")
    if attn_pkg is not None:
        monkeypatch.setattr(attn_pkg, "unified_attention", fake, raising=False)

    q = torch.empty((8, 32, 64), dtype=torch.float8_e4m3fn)
    k = torch.empty((1, 4, 4, 64, 16), dtype=torch.float8_e4m3fn)
    v = torch.empty((1, 4, 4, 64, 16), dtype=torch.float8_e4m3fn)
    out = torch.empty((8, 32, 64), dtype=torch.bfloat16)
    cu_seqlens_q = torch.tensor([0, 8], dtype=torch.int32)
    seqused_k = torch.tensor([128], dtype=torch.int32)
    block_table = torch.zeros((1, 2), dtype=torch.int32)

    ran = balanced.balanced_verify_attention(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        seqused_k,
        8,
        128,
        0.125,
        (-1, -1),
        block_table,
        None,
        None,
        None,
    )
    assert ran is False
    assert captured.get("bidirectional_query_block") is False
    assert captured["max_seqlen_q"] == 8
    assert captured["shuffled_kv_cache"] is True


# ── FlyDSL attention route and Triton/Gluon fallback ──────────────────────


def _fake_flydsl_entry(record, *, with_gate=True, returns_out=True):
    """Fake public router matching the public router ABI, recording kwargs.

    ``segments``/``partials`` default to None: ATOM leaves the runtime split
    selection and workspace to the public router."""

    def _record(**kwargs):
        record.append(kwargs)
        return kwargs["out"] if returns_out else None

    if with_gate:

        def entry(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            max_seqlen_q,
            seqused_k,
            max_seqlen_k,
            softmax_scale,
            causal,
            window_size,
            block_table,
            softcap,
            q_descale,
            k_descale,
            v_descale,
            q_scales=None,
            alibi_slopes=None,
            output_scale=None,
            qq_bias=None,
            sinks=None,
            shuffled_kv_cache=None,
            skip_reduce=False,
            backend=None,
            equal_seqlen_q=False,
            attn_work=None,
            force_fp8_pv_on_fp4_kv_cache=False,
            output_gate=None,
            output_rows=None,
            bidirectional_query_block=False,
            output_gate_norm_eps=None,
            segments=None,
            partials=None,
        ):
            return _record(
                q=q,
                k=k,
                v=v,
                out=out,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                block_table=block_table,
                softcap=softcap,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                q_scales=q_scales,
                alibi_slopes=alibi_slopes,
                output_scale=output_scale,
                qq_bias=qq_bias,
                sinks=sinks,
                shuffled_kv_cache=shuffled_kv_cache,
                skip_reduce=skip_reduce,
                backend=backend,
                equal_seqlen_q=equal_seqlen_q,
                attn_work=attn_work,
                force_fp8_pv_on_fp4_kv_cache=force_fp8_pv_on_fp4_kv_cache,
                output_gate=output_gate,
                output_rows=output_rows,
                bidirectional_query_block=bidirectional_query_block,
                output_gate_norm_eps=output_gate_norm_eps,
                segments=segments,
                partials=partials,
            )

        return entry

    def entry_no_gate(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        q_scales=None,
        alibi_slopes=None,
        output_scale=None,
        qq_bias=None,
        sinks=None,
        shuffled_kv_cache=None,
        skip_reduce=False,
        backend=None,
        equal_seqlen_q=False,
        attn_work=None,
        force_fp8_pv_on_fp4_kv_cache=False,
        output_rows=None,
        bidirectional_query_block=False,
        segments=None,
        partials=None,
    ):
        return _record(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            block_table=block_table,
            softcap=softcap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            q_scales=q_scales,
            alibi_slopes=alibi_slopes,
            output_scale=output_scale,
            qq_bias=qq_bias,
            sinks=sinks,
            shuffled_kv_cache=shuffled_kv_cache,
            skip_reduce=skip_reduce,
            backend=backend,
            equal_seqlen_q=equal_seqlen_q,
            attn_work=attn_work,
            force_fp8_pv_on_fp4_kv_cache=force_fp8_pv_on_fp4_kv_cache,
            output_gate=None,
            output_rows=output_rows,
            bidirectional_query_block=bidirectional_query_block,
            output_gate_norm_eps=None,
            segments=segments,
            partials=partials,
        )

    return entry_no_gate


def _patch_legacy_driver(monkeypatch, record, *, with_norm_eps):
    """Patch aiter's Triton/Gluon unified_attention driver.

    ``with_norm_eps`` selects an aiter with or without the
    output_gate_norm_eps argument."""
    import types

    fake = types.ModuleType("aiter.ops.triton.unified_attention")

    def _common(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        alibi_slopes=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        sinks=None,
        shuffled_kv_cache=False,
        output_gate=None,
        output_gate_norm_eps=None,
    ):
        record.append(
            {
                "q": q,
                "k": k,
                "v": v,
                "out": out,
                "cu_seqlens_q": cu_seqlens_q,
                "seqused_k": seqused_k,
                "max_seqlen_q": max_seqlen_q,
                "max_seqlen_k": max_seqlen_k,
                "softmax_scale": softmax_scale,
                "causal": causal,
                "window_size": window_size,
                "block_table": block_table,
                "q_descale": q_descale,
                "k_descale": k_descale,
                "v_descale": v_descale,
                "sinks": sinks,
                "shuffled_kv_cache": shuffled_kv_cache,
                "output_gate": output_gate,
                "output_gate_norm_eps": output_gate_norm_eps,
            }
        )
        return out

    if with_norm_eps:
        unified_attention = _common
    else:

        def unified_attention(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            max_seqlen_q,
            seqused_k,
            max_seqlen_k,
            softmax_scale,
            causal,
            window_size,
            block_table,
            softcap,
            alibi_slopes=None,
            q_descale=None,
            k_descale=None,
            v_descale=None,
            sinks=None,
            shuffled_kv_cache=False,
            output_gate=None,
        ):
            return _common(
                q,
                k,
                v,
                out,
                cu_seqlens_q,
                max_seqlen_q,
                seqused_k,
                max_seqlen_k,
                softmax_scale,
                causal,
                window_size,
                block_table,
                softcap,
                alibi_slopes=alibi_slopes,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                sinks=sinks,
                shuffled_kv_cache=shuffled_kv_cache,
                output_gate=output_gate,
                output_gate_norm_eps=None,
            )

    fake.unified_attention = unified_attention
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.unified_attention", fake)
    pkg = sys.modules.get("aiter.ops.triton")
    if pkg is not None:
        monkeypatch.setattr(pkg, "unified_attention", fake, raising=False)
    attn_pkg = sys.modules.get("aiter.ops.triton.attention")
    if attn_pkg is not None:
        monkeypatch.setattr(attn_pkg, "unified_attention", fake, raising=False)
    return fake


def _muse_io(
    num_seqs=2,
    q_len=8,
    max_seqlen_k=64,
    with_gate=True,
    page=64,
    heads=32,
    kv_heads=4,
):
    tokens = num_seqs * q_len
    q = torch.zeros((tokens, heads, 64), dtype=torch.bfloat16)
    k = torch.zeros((tokens, kv_heads, 64), dtype=torch.bfloat16)
    v = torch.zeros((tokens, kv_heads, 64), dtype=torch.bfloat16)
    pages = -(-max_seqlen_k // page)
    k_cache = torch.zeros((2, kv_heads, 4, page, 16), dtype=torch.float8_e4m3fn)
    v_cache = torch.zeros((2, kv_heads, page // 16, 64, 16), dtype=torch.float8_e4m3fn)
    k_scale = torch.ones(1, dtype=torch.float32)
    v_scale = torch.ones(1, dtype=torch.float32)
    gate = (
        torch.zeros((tokens, heads * 64), dtype=torch.bfloat16) if with_gate else None
    )
    meta = SimpleNamespace(
        cu_seqlens_q=torch.arange(num_seqs + 1, dtype=torch.int32) * q_len,
        context_lens=torch.full((num_seqs,), max_seqlen_k, dtype=torch.int32),
        max_seqlen_q=q_len,
        max_seqlen_k=max_seqlen_k,
        page_tables=torch.zeros((num_seqs, pages), dtype=torch.int32),
        page_tables_swa=torch.zeros((num_seqs, pages), dtype=torch.int32),
    )
    fwd_ctx = SimpleNamespace(
        context=SimpleNamespace(is_prefill=False, scheduled_bs=num_seqs),
        attn_metadata=meta,
    )
    return q, k, v, k_cache, v_cache, k_scale, v_scale, gate, fwd_ctx


def _make_impl(
    stack, *, backend="auto", entry=None, sliding_window=2048, norm_eps=1e-6
):
    cls = stack["muse_fixed_fp8"].MuseFixedFp8Attention
    impl = object.__new__(cls)
    impl.layer_num = 0
    impl.sliding_window = sliding_window
    impl.muse_norm_eps = norm_eps
    impl.scale = 0.125
    impl.sinks = None
    impl.swa_hybrid = False
    impl._gate = None
    impl._gate_done = False
    impl.attn_backend = backend
    impl._flydsl_entry = entry
    return impl


def _run_impl(impl, io):
    q, k, v, k_cache, v_cache, k_scale, v_scale, gate, fwd_ctx = io
    impl._gate = gate
    return impl._read_fp8_pages(q, k, v, k_cache, v_cache, k_scale, v_scale, fwd_ctx)


def test_one_token_prefill_routes_to_flydsl(stack, monkeypatch):
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=1, max_seqlen_k=64, with_gate=True)
    io[-1].context.is_prefill = True

    _run_impl(impl, io)

    assert len(entry_record) == 1 and driver_record == []
    assert entry_record[0]["max_seqlen_q"] == 1


def test_flydsl_verify_call_carries_muse_abi_and_gate(stack, monkeypatch):
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=128, with_gate=True)
    _q, _k, _v, k_cache, v_cache, k_scale, v_scale, gate, _fwd_ctx = io

    out = _run_impl(impl, io)

    assert len(entry_record) == 1 and driver_record == []
    call = entry_record[0]
    assert call["q"].dtype == torch.float8_e4m3fn
    assert call["k"] is k_cache and call["v"] is v_cache
    assert call["out"] is out
    assert call["shuffled_kv_cache"] is True
    assert call["causal"] is True
    assert call["q_descale"] is None
    assert call["k_descale"] is k_scale and call["v_descale"] is v_scale
    assert call["window_size"] == (2047, 0)
    assert call["max_seqlen_q"] == 8 and call["max_seqlen_k"] == 128
    assert call["cu_seqlens_q"].tolist() == [0, 8, 16]
    assert call["seqused_k"].tolist() == [128, 128]
    assert tuple(call["block_table"].shape) == (2, 2)
    assert call["backend"] == "flydsl"
    assert call["segments"] is None and call["partials"] is None
    assert call["output_gate"] is gate
    assert call["output_gate_norm_eps"] == 1e-6
    assert impl._gate_done is True
    assert out.shape == (16, 32, 64) and out.dtype == torch.bfloat16


def test_flydsl_prefill_call_fuses_gate_via_router(stack, monkeypatch):
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=-1)
    io = _muse_io(num_seqs=2, q_len=16, max_seqlen_k=64, with_gate=True)
    io[-1].context.is_prefill = True
    gate = io[7]

    out = _run_impl(impl, io)

    assert len(entry_record) == 1 and driver_record == []
    call = entry_record[0]
    # Prefill also passes the gate for kernel fusion via the public router.
    assert call["backend"] == "flydsl"
    assert call["output_gate"] is gate
    assert call["output_gate_norm_eps"] == 1e-6
    assert call["window_size"] == (-1, -1)
    assert call["shuffled_kv_cache"] is True
    assert call["q_descale"] is None
    assert call["max_seqlen_q"] == 16
    assert impl._gate_done is True
    assert out.shape == (32, 32, 64)


def test_legacy_backend_forces_driver_and_never_passes_gate(stack, monkeypatch):
    driver_record = []

    def boom(**_kwargs):
        raise AssertionError("router must not be called with backend='legacy'")

    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    impl = _make_impl(stack, backend="legacy", entry=boom, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True)

    out = _run_impl(impl, io)

    assert len(driver_record) == 1
    call = driver_record[0]
    # The dev arm never passes the Muse gate to the Triton/Gluon driver:
    # _gate_done stays False so forward applies the FlyDSL attn_out_gate
    # epilogue.
    assert call["output_gate"] is None
    assert call["output_gate_norm_eps"] is None
    assert call["shuffled_kv_cache"] is True
    assert call["window_size"] == (2047, 0)
    assert impl._gate_done is False
    assert out.shape == (16, 32, 64)


def test_legacy_driver_never_receives_gate_even_if_driver_has_norm_eps(
    stack, monkeypatch
):
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    impl = _make_impl(stack, backend="legacy", entry=None, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True)

    out = _run_impl(impl, io)

    assert len(driver_record) == 1
    call = driver_record[0]
    assert call["output_gate"] is None
    assert call["output_gate_norm_eps"] is None
    assert impl._gate_done is False
    assert out.shape == (16, 32, 64)


def test_legacy_full_verify_uses_balanced_and_keeps_gate(stack, monkeypatch):
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=False)
    balanced = stack["muse_balanced_attn"]
    calls = []

    def fake_balanced(*args, **kwargs):
        calls.append((args, kwargs))
        return True

    monkeypatch.setattr(balanced, "balanced_verify_attention", fake_balanced)
    impl = _make_impl(stack, backend="legacy", entry=None, sliding_window=-1)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=128, with_gate=True)
    gate = io[7]

    out = _run_impl(impl, io)

    assert driver_record == []
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0].dtype == torch.float8_e4m3fn
    assert args[9] == (-1, -1)
    assert tuple(args[10].shape) == (2, 2)
    assert kwargs["gate"] is gate
    assert kwargs["gate_norm_eps"] == 1e-6
    assert impl._gate_done is True
    assert out.shape == (16, 32, 64)


def test_legacy_full_verify_balanced_declines_then_driver(stack, monkeypatch):
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=False)
    balanced = stack["muse_balanced_attn"]
    monkeypatch.setattr(balanced, "balanced_verify_attention", lambda *a, **k: False)
    impl = _make_impl(stack, backend="legacy", entry=None, sliding_window=-1)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=128, with_gate=True)

    out = _run_impl(impl, io)

    assert len(driver_record) == 1
    assert driver_record[0]["output_gate"] is None
    assert impl._gate_done is False
    assert out.shape == (16, 32, 64)


def test_auto_full_verify_routes_to_flydsl_router_and_strict_overrides(
    stack, monkeypatch
):
    fly = stack["muse_flydsl_attn"]
    assert not hasattr(fly, "auto_keeps_balanced_verify")
    balanced = stack["muse_balanced_attn"]
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)

    def fail_balanced(*_args, **_kwargs):
        raise AssertionError("auto/flydsl full verify must not use dev_balanced")

    monkeypatch.setattr(balanced, "balanced_verify_attention", fail_balanced)

    # auto: full-attention uniform q8 verify goes through the public router with
    # no explicit segments/partials, so the router selects its FlyDSL balanced
    # path automatically; no dev-balanced branch.
    entry_record = []
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=-1)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True)
    out = _run_impl(impl, io)
    assert len(entry_record) == 1 and driver_record == []
    call = entry_record[0]
    assert call["backend"] == "flydsl"
    assert call["segments"] is None and call["partials"] is None
    assert call["window_size"] == (-1, -1)
    assert call["output_gate"] is io[7]
    assert call["output_gate_norm_eps"] == 1e-6
    assert impl._gate_done is True
    assert out.shape == (16, 32, 64)

    # backend="flydsl" (strict) exercises the same router path.
    entry_record.clear()
    impl = _make_impl(stack, backend="flydsl", entry=entry, sliding_window=-1)
    out = _run_impl(impl, io)
    assert len(entry_record) == 1 and driver_record == []
    assert entry_record[0]["backend"] == "flydsl"
    assert impl._gate_done is True
    assert out.shape == (16, 32, 64)

    # auto full verify decline stays fail-loud (no balanced/legacy fallback).
    entry_record.clear()
    entry_none = _fake_flydsl_entry(entry_record, returns_out=False)
    impl = _make_impl(stack, backend="auto", entry=entry_none, sliding_window=-1)
    with pytest.raises(fly.FlydslDeclined, match="declined the call"):
        _run_impl(impl, io)
    assert len(entry_record) == 1 and driver_record == []


def test_strict_flydsl_backend_raises_on_unavailable_or_ineligible(stack, monkeypatch):
    fly = stack["muse_flydsl_attn"]

    # No FlyDSL entry installed.
    impl = _make_impl(stack, backend="flydsl", entry=None, sliding_window=2048)
    with pytest.raises(fly.FlydslDeclined, match="unavailable"):
        _run_impl(impl, _muse_io(num_seqs=1, q_len=8, max_seqlen_k=64))

    # Pure decode (q_len 1) is not served by the D64 fp8_extend kernel.
    entry = _fake_flydsl_entry([])
    impl = _make_impl(stack, backend="flydsl", entry=entry, sliding_window=2048)
    with pytest.raises(fly.FlydslDeclined, match="pure decode"):
        _run_impl(impl, _muse_io(num_seqs=1, q_len=1, max_seqlen_k=64))

    # The entry itself declined (returned None).
    entry = _fake_flydsl_entry([], returns_out=False)
    impl = _make_impl(stack, backend="flydsl", entry=entry, sliding_window=2048)
    with pytest.raises(fly.FlydslDeclined, match="declined the call"):
        _run_impl(impl, _muse_io(num_seqs=1, q_len=8, max_seqlen_k=64))


def test_flydsl_decline_reason_rules(stack):
    fly = stack["muse_flydsl_attn"]
    entry = _fake_flydsl_entry([])
    entry_no_gate = _fake_flydsl_entry([], with_gate=False)

    def args(**overrides):
        tokens = 16
        base = {
            "q": torch.zeros((tokens, 32, 64), dtype=torch.float8_e4m3fn),
            "k": torch.zeros((2, 4, 4, 64, 16), dtype=torch.float8_e4m3fn),
            "v": torch.zeros((2, 4, 4, 64, 16), dtype=torch.float8_e4m3fn),
            "out": torch.zeros((tokens, 32, 64), dtype=torch.bfloat16),
            "cu_seqlens_q": torch.tensor([0, 8, 16], dtype=torch.int32),
            "max_seqlen_q": 8,
            "seqused_k": torch.tensor([64, 64], dtype=torch.int32),
            "max_seqlen_k": 64,
            "softmax_scale": 0.125,
            "window_size": (2047, 0),
            "block_table": torch.zeros((2, 1), dtype=torch.int32),
            "k_descale": torch.ones(1, dtype=torch.float32),
            "v_descale": torch.ones(1, dtype=torch.float32),
            "sinks": None,
            "gate": torch.zeros((tokens, 2048), dtype=torch.bfloat16),
            "gate_norm_eps": 1e-6,
        }
        base.update(overrides)
        return base

    assert fly.flydsl_decline_reason(entry, **args()) is None
    assert fly.flydsl_decline_reason(entry, **args(window_size=(-1, -1))) is None
    assert fly.flydsl_decline_reason(entry_no_gate, **args(gate=None)) is None
    assert "lacks the Muse ABI" in fly.flydsl_decline_reason(entry_no_gate, **args())
    assert "pure decode" in fly.flydsl_decline_reason(entry, **args(max_seqlen_q=1))
    assert (
        fly.flydsl_decline_reason(entry, **args(max_seqlen_q=1, is_prefill=True))
        is None
    )
    for bad_window in ((2048, 0), (2047, 1), (1023, 0), (0, 0), (1, 0)):
        assert "window_size" in fly.flydsl_decline_reason(
            entry, **args(window_size=bad_window)
        ), bad_window
    assert "sinks" in fly.flydsl_decline_reason(entry, **args(sinks=torch.zeros(32)))
    assert "KV cache" in fly.flydsl_decline_reason(
        entry,
        **args(
            k=torch.zeros((2, 64, 4, 64), dtype=torch.float8_e4m3fn),
            v=torch.zeros((2, 64, 4, 64), dtype=torch.float8_e4m3fn),
        ),
    )
    assert "output_gate must be" in fly.flydsl_decline_reason(
        entry, **args(gate=torch.zeros((8, 2048), dtype=torch.bfloat16))
    )
    assert "output_gate needs" in fly.flydsl_decline_reason(
        entry, **args(gate_norm_eps=None)
    )
    for bad_eps in (0.0, -1.0, float("nan"), float("inf")):
        assert "output_gate needs" in fly.flydsl_decline_reason(
            entry, **args(gate_norm_eps=bad_eps)
        ), bad_eps
    assert "no columns" in fly.flydsl_decline_reason(
        entry, **args(block_table=torch.zeros((2, 0), dtype=torch.int32))
    )
    assert "k_descale is required" in fly.flydsl_decline_reason(
        entry, **args(k_descale=None)
    )
    assert "v_descale is required" in fly.flydsl_decline_reason(
        entry, **args(v_descale=None)
    )
    assert "k_descale must be" in fly.flydsl_decline_reason(
        entry, **args(k_descale=torch.ones(1, dtype=torch.float16))
    )
    assert "k_descale must be" in fly.flydsl_decline_reason(
        entry, **args(k_descale=torch.ones(2, dtype=torch.float32))
    )
    assert "q_descale must be None" in fly.flydsl_decline_reason(
        entry, **args(q_descale=torch.ones(1, dtype=torch.float16))
    )
    assert "q must be contiguous" in fly.flydsl_decline_reason(
        entry,
        **args(
            q=torch.zeros((16, 64, 32), dtype=torch.float8_e4m3fn).transpose(1, 2),
        ),
    )
    assert "out must be contiguous" in fly.flydsl_decline_reason(
        entry,
        **args(
            out=torch.zeros((16, 32, 128), dtype=torch.bfloat16)[..., ::2],
        ),
    )
    assert "cu_seqlens_q must be contiguous" in fly.flydsl_decline_reason(
        entry,
        **args(cu_seqlens_q=torch.tensor([0, 0, 8, 0, 16], dtype=torch.int32)[::2]),
    )
    assert "seqused_k must be 1-D with unit stride" in fly.flydsl_decline_reason(
        entry,
        **args(seqused_k=torch.tensor([64, 0, 64], dtype=torch.int32)[::2]),
    )
    assert "row-contiguous" in fly.flydsl_decline_reason(
        entry,
        **args(block_table=torch.zeros((2, 2), dtype=torch.int32).t()),
    )
    assert "int32" in fly.flydsl_decline_reason(
        entry,
        **args(block_table=torch.zeros((2, 1), dtype=torch.int64)),
    )
    assert "q_descale" not in str(
        fly.flydsl_decline_reason(entry, **args(q_descale=None))
    )
    assert "q must be" in fly.flydsl_decline_reason(
        entry,
        **args(
            q=torch.zeros((16, 32, 128), dtype=torch.float8_e4m3fn),
            out=torch.zeros((16, 32, 128), dtype=torch.bfloat16),
        ),
    )

    def kwargs_only(**kwargs):
        return None

    assert fly.flydsl_supports(kwargs_only, with_gate=False) is False


def test_normalize_backend_module_constant_and_config_field(stack, monkeypatch):
    fly = stack["muse_flydsl_attn"]
    assert fly.MUSE_ATTN_BACKEND_DEFAULT == "auto"
    assert fly.normalize_attn_backend(None) == "auto"
    assert fly.normalize_attn_backend("triton") == "legacy"
    assert fly.normalize_attn_backend("GLUON") == "legacy"
    with pytest.raises(ValueError, match="unknown Muse attention backend"):
        fly.normalize_attn_backend("bogus")
    monkeypatch.setattr(fly, "MUSE_ATTN_BACKEND_DEFAULT", "legacy")
    assert fly.normalize_attn_backend(None) == "legacy"

    import argparse
    from dataclasses import fields

    from atom.config import Config
    from atom.model_engine.arg_utils import EngineArgs

    assert "muse_attn_backend" in {f.name for f in fields(Config)}
    assert "muse_attn_backend" in {f.name for f in fields(EngineArgs)}
    parser = EngineArgs.add_cli_args(argparse.ArgumentParser())
    assert parser.parse_args([]).muse_attn_backend == "auto"
    assert (
        parser.parse_args(["--muse-attn-backend", "legacy"]).muse_attn_backend
        == "legacy"
    )


def test_balanced_head_rms_gate_is_local_without_aiter_9815(stack, monkeypatch):
    import importlib.util
    import types
    from pathlib import Path

    balanced = stack["muse_balanced_attn"]
    src = Path(balanced.__file__).read_text()
    assert "_triton_kernels" not in src
    assert "from atom.models.muse_spark.triton import _head_rms_gate" in src
    fake = types.ModuleType(
        "aiter.ops.triton._triton_kernels.attention.unified_attention"
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.triton._triton_kernels.attention.unified_attention",
        fake,
    )
    spec = importlib.util.spec_from_file_location(
        "_muse_balanced_attn_no_9815", balanced.__file__
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._head_rms_gate is stack["muse_triton"]._head_rms_gate


def test_attention_backend_marker(stack):
    fly = stack["muse_flydsl_attn"]
    entry = _fake_flydsl_entry([])
    entry_no_gate = _fake_flydsl_entry([], with_gate=False)
    messages = []
    logger = SimpleNamespace(info=lambda fmt, *args: messages.append(fmt % args))

    def impls(n, backend, entry_):
        return [
            SimpleNamespace(attn_backend=backend, _flydsl_entry=entry_)
            for _ in range(n)
        ]

    fly.log_attention_backend(impls(62, "auto", entry), logger=logger)
    assert messages[-1] == "FlyDSL Muse attention: backend=flydsl on 62/62 layers"

    fly.log_attention_backend(impls(62, "legacy", entry), logger=logger)
    assert messages[-1] == "FlyDSL Muse attention: backend=legacy on 0/62 layers"

    fly.log_attention_backend(impls(62, "auto", None), logger=logger)
    assert messages[-1] == "FlyDSL Muse attention: backend=legacy on 0/62 layers"

    # An entry without the gate ABI is not ready for Muse's verify calls.
    fly.log_attention_backend(impls(62, "flydsl", entry_no_gate), logger=logger)
    assert messages[-1] == "FlyDSL Muse attention: backend=legacy on 0/62 layers"

    fly.log_attention_backend(
        impls(30, "auto", entry) + impls(32, "legacy", None), logger=logger
    )
    assert messages[-1] == "FlyDSL Muse attention: backend=mixed on 30/62 layers"

    # Non-Muse attention impls (no attn_backend) are ignored, and an empty
    # list logs nothing.
    fly.log_attention_backend([None, object()], logger=logger)
    assert len(messages) == 5


def test_block_table_width_rounds_up_for_odd_pages(stack):
    from atom.model_ops.attentions.backends import block_table_width

    # max_model_len 131008 = 2047 pages of 64 tokens (odd), 4 kernel
    # pages per scheduler block; floor rounding gave 2044 expanded pages.
    assert block_table_width(131008, 64, 4) == 512
    assert block_table_width(131008, 64, 4) * 4 >= -(-131008 // 64)
    assert block_table_width(131072, 64, 4) == 512
    assert block_table_width(131008, 64, 2) == 1024
    assert block_table_width(1000, 64, 1) == 16
    assert block_table_width(1, 64, 4) == 1
    assert block_table_width(65, 64, 4) == 1
    assert block_table_width(256, 64, 4) == 1
    assert block_table_width(257, 64, 4) == 2
    assert block_table_width(131008, 16, 4) == 2047
    assert block_table_width(131008, 16, 4) * 4 == 8188


def test_flydsl_narrow_block_table_declines_and_fixed_width_passes(stack, monkeypatch):
    fly = stack["muse_flydsl_attn"]
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=131008, with_gate=True)
    meta = io[-1].attn_metadata
    # 2044 pages of 64 tokens = 130816 < 131008: a narrow table must decline,
    # never be clamped into acceptance.
    meta.page_tables = torch.zeros((2, 2044), dtype=torch.int32)
    meta.page_tables_swa = torch.zeros((2, 2044), dtype=torch.int32)

    # covered path (SW verify under auto): a narrow table declines and
    # raises; it never falls back to the legacy driver.
    with pytest.raises(fly.FlydslDeclined, match="block_table has 2044 pages"):
        _run_impl(impl, io)
    assert entry_record == [] and driver_record == []
    assert "block_table has 2044 pages of 64 tokens" in (
        fly.flydsl_decline_reason(
            entry,
            q=io[0].to(torch.float8_e4m3fn),
            k=io[3],
            v=io[4],
            out=torch.zeros((16, 32, 64), dtype=torch.bfloat16),
            cu_seqlens_q=meta.cu_seqlens_q,
            max_seqlen_q=meta.max_seqlen_q,
            seqused_k=meta.context_lens,
            max_seqlen_k=meta.max_seqlen_k,
            softmax_scale=impl.scale,
            window_size=(2047, 0),
            block_table=meta.page_tables,
            k_descale=io[5],
            v_descale=io[6],
            sinks=None,
            gate=io[7],
            gate_norm_eps=impl.muse_norm_eps,
        )
    )
    impl_strict = _make_impl(stack, backend="flydsl", entry=entry, sliding_window=2048)
    with pytest.raises(fly.FlydslDeclined, match="block_table has 2044 pages"):
        _run_impl(impl_strict, io)

    # With the builder's ceil-rounded width (2047 pages = 131008 tokens) the
    # metadata bound is accepted unchanged.
    entry_record.clear()
    driver_record.clear()
    meta.page_tables = torch.zeros((2, 2047), dtype=torch.int32)
    meta.page_tables_swa = torch.zeros((2, 2047), dtype=torch.int32)
    _run_impl(impl, io)
    assert len(entry_record) == 1 and driver_record == []
    assert entry_record[0]["max_seqlen_k"] == 131008

    # A wider table never inflates the bound either.
    entry_record.clear()
    meta.page_tables = torch.zeros((2, 2048), dtype=torch.int32)
    meta.page_tables_swa = torch.zeros((2, 2048), dtype=torch.int32)
    _run_impl(impl, io)
    assert entry_record[0]["max_seqlen_k"] == 131008


def test_flydsl_graph_page16_table_width_from_ceil_passes(stack, monkeypatch):
    """Graph capture passes max_seqlen_k=model_max_len; the Muse ceil-rounded
    block_table_width gives the page-16 table enough pages."""
    from atom.model_ops.attentions.backends import block_table_width

    stack["muse_flydsl_attn"]
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=131008, with_gate=True, page=16)
    pages = block_table_width(131008, 16, 4) * 4
    assert pages == -(-131008 // 16) == 8188
    meta = io[-1].attn_metadata
    meta.page_tables = torch.zeros((2, pages), dtype=torch.int32)
    meta.page_tables_swa = torch.zeros((2, pages), dtype=torch.int32)

    out = _run_impl(impl, io)

    assert len(entry_record) == 1 and driver_record == []
    assert entry_record[0]["max_seqlen_k"] == 131008
    assert entry_record[0]["k"].shape[3] == 16
    assert out.shape == (16, 32, 64)


def test_flydsl_accepts_numpy_integral_max_seqlen(stack, monkeypatch):
    import numpy as np

    fly = stack["muse_flydsl_attn"]
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True)
    meta = io[-1].attn_metadata
    meta.max_seqlen_q = np.int64(8)
    meta.max_seqlen_k = np.int64(64)

    out = _run_impl(impl, io)

    assert len(entry_record) == 1 and driver_record == []
    call = entry_record[0]
    assert call["max_seqlen_q"] == 8
    assert type(call["max_seqlen_q"]) is int
    assert call["max_seqlen_k"] == 64
    assert type(call["max_seqlen_k"]) is int
    assert out.shape == (16, 32, 64)

    entry = _fake_flydsl_entry([])
    args = {
        "q": torch.zeros((16, 32, 64), dtype=torch.float8_e4m3fn),
        "k": torch.zeros((2, 4, 4, 64, 16), dtype=torch.float8_e4m3fn),
        "v": torch.zeros((2, 4, 4, 64, 16), dtype=torch.float8_e4m3fn),
        "out": torch.zeros((16, 32, 64), dtype=torch.bfloat16),
        "cu_seqlens_q": torch.tensor([0, 8, 16], dtype=torch.int32),
        "max_seqlen_q": np.int32(8),
        "seqused_k": torch.tensor([64, 64], dtype=torch.int32),
        "max_seqlen_k": np.int32(64),
        "softmax_scale": 0.125,
        "window_size": (2047, 0),
        "block_table": torch.zeros((2, 1), dtype=torch.int32),
        "k_descale": torch.ones(1, dtype=torch.float32),
        "v_descale": torch.ones(1, dtype=torch.float32),
        "sinks": None,
        "gate": None,
    }
    assert fly.flydsl_decline_reason(entry, **args) is None
    assert fly.flydsl_decline_reason(
        entry, **{**args, "max_seqlen_q": np.int64(1)}
    ) == fly.flydsl_decline_reason(entry, **{**args, "max_seqlen_q": 1})


def test_muse_backend_hash_factor_is_model_scoped():
    from atom.config import _muse_attn_backend_hash_factor

    other = SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])
    muse = SimpleNamespace(model_type="muse_spark_text", architectures=[])
    muse_arch = SimpleNamespace(
        model_type="x", architectures=["MuseSparkForConditionalGeneration"]
    )
    assert _muse_attn_backend_hash_factor("auto", other) is None
    # Before Config.__post_init__ fills hf_config, keep the factor.
    assert _muse_attn_backend_hash_factor("auto", None) == (
        "muse_attn_backend",
        "auto",
    )
    assert _muse_attn_backend_hash_factor("legacy", other) == (
        "muse_attn_backend",
        "legacy",
    )
    assert _muse_attn_backend_hash_factor("auto", muse) == (
        "muse_attn_backend",
        "auto",
    )
    assert _muse_attn_backend_hash_factor("flydsl", muse_arch) == (
        "muse_attn_backend",
        "flydsl",
    )


def test_flydsl_accepts_page16_baseline_layout_and_page32_rejected(stack, monkeypatch):
    fly = stack["muse_flydsl_attn"]
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True, page=16)
    _q, _k, _v, k_cache, v_cache, _k_scale, _v_scale, gate, fwd_ctx = io
    assert tuple(k_cache.shape) == (2, 4, 4, 16, 16)
    assert tuple(v_cache.shape) == (2, 4, 1, 64, 16)

    out = _run_impl(impl, io)

    assert len(entry_record) == 1 and driver_record == []
    call = entry_record[0]
    assert call["k"] is k_cache and call["v"] is v_cache
    assert call["max_seqlen_k"] == 64  # 4 kernel pages of 16 tokens
    assert call["shuffled_kv_cache"] is True
    assert call["output_gate"] is gate
    assert impl._gate_done is True
    assert out.shape == (16, 32, 64)

    # Narrower page-16 table (3 pages = 48 tokens < max_seqlen_k 64): covered
    # covered path declines and raises instead of clamping/falling back.
    entry_record.clear()
    driver_record.clear()
    meta = fwd_ctx.attn_metadata
    meta.page_tables = torch.zeros((2, 3), dtype=torch.int32)
    meta.page_tables_swa = torch.zeros((2, 3), dtype=torch.int32)
    with pytest.raises(fly.FlydslDeclined, match="block_table has 3 pages"):
        _run_impl(impl, io)
    assert entry_record == [] and driver_record == []

    # Page 32 is not a Muse layout ATOM produces.
    base = {
        "q": torch.zeros((16, 32, 64), dtype=torch.float8_e4m3fn),
        "k": torch.zeros((2, 4, 4, 32, 16), dtype=torch.float8_e4m3fn),
        "v": torch.zeros((2, 4, 2, 64, 16), dtype=torch.float8_e4m3fn),
        "out": torch.zeros((16, 32, 64), dtype=torch.bfloat16),
        "cu_seqlens_q": torch.tensor([0, 8, 16], dtype=torch.int32),
        "max_seqlen_q": 8,
        "seqused_k": torch.tensor([64, 64], dtype=torch.int32),
        "max_seqlen_k": 64,
        "softmax_scale": 0.125,
        "window_size": (2047, 0),
        "block_table": torch.zeros((2, 4), dtype=torch.int32),
        "k_descale": torch.ones(1, dtype=torch.float32),
        "v_descale": torch.ones(1, dtype=torch.float32),
        "sinks": None,
        "gate": None,
    }
    assert "KV cache" in fly.flydsl_decline_reason(entry, **base)


def test_block_table_columns_scopes_ceil_to_muse_only():
    from atom.model_ops.attentions.backends import (
        block_table_columns,
        block_table_width,
    )

    other = SimpleNamespace(model_type="llama", architectures=["LlamaForCausalLM"])
    muse = SimpleNamespace(model_type="muse_spark_text", architectures=[])
    muse_arch = SimpleNamespace(
        model_type="x", architectures=["MuseSparkForConditionalGeneration"]
    )
    for block_size in (16, 64):
        for ratio in (1, 2, 4):
            for max_len in (1, 64, 65, 256, 257, 1000, 131008, 131072):
                pages = -(-max_len // block_size)
                legacy = pages // ratio
                # Non-Muse models keep the exact existing floor width.
                assert block_table_columns(max_len, block_size, ratio, other) == legacy
                # Muse (model_type or architecture) gets the ceil width.
                expected = block_table_width(max_len, block_size, ratio)
                assert block_table_columns(max_len, block_size, ratio, muse) == expected
                assert (
                    block_table_columns(max_len, block_size, ratio, muse_arch)
                    == expected
                )
                assert expected * ratio >= pages
                # block_ratio == 1 is unchanged for every model.
                if ratio == 1:
                    assert expected == legacy
    # Named odd-page cases: Muse gains the missing scheduler block, non-Muse does not.
    assert block_table_columns(131008, 64, 4, other) == 511
    assert block_table_columns(131008, 64, 4, muse) == 512
    assert block_table_columns(131008, 16, 4, other) == 2047
    assert block_table_columns(131008, 16, 4, muse) == 2047


def test_adapter_accepts_public_router_main_signature(stack, monkeypatch):
    """Mirror the public router signature (backend, output_gate_norm_eps,
    runtime segments/partials) and verify ATOM calls it via backend="flydsl"
    while leaving split-KV segments/workspace to the router."""
    _UNSET = object()
    fly = stack["muse_flydsl_attn"]
    record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)

    def router(
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        max_seqlen_q,
        seqused_k,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_size,
        block_table,
        softcap,
        q_descale,
        k_descale,
        v_descale,
        q_scales=None,
        alibi_slopes=None,
        output_scale=None,
        qq_bias=None,
        sinks=None,
        shuffled_kv_cache=None,
        skip_reduce=False,
        backend=None,
        equal_seqlen_q=False,
        attn_work=None,
        force_fp8_pv_on_fp4_kv_cache=False,
        output_gate=None,
        output_rows=None,
        bidirectional_query_block=False,
        output_gate_norm_eps=None,
        segments=_UNSET,
        partials=_UNSET,
    ):
        record.append(
            {
                "backend": backend,
                "segments_set": segments is not _UNSET,
                "partials_set": partials is not _UNSET,
                "output_gate": output_gate,
                "output_gate_norm_eps": output_gate_norm_eps,
                "shuffled_kv_cache": shuffled_kv_cache,
                "max_seqlen_q": max_seqlen_q,
                "out": out,
            }
        )
        return out

    assert fly.flydsl_supports(router, with_gate=True)
    impl = _make_impl(stack, backend="auto", entry=router, sliding_window=2048)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True, page=16)
    out = _run_impl(impl, io)
    assert len(record) == 1 and driver_record == []
    call = record[0]
    assert call["backend"] == "flydsl"
    assert call["segments_set"] is False
    assert call["partials_set"] is False
    assert call["output_gate"] is io[7]
    assert call["output_gate_norm_eps"] == 1e-6
    assert call["shuffled_kv_cache"] is True
    assert call["max_seqlen_q"] == 8
    assert call["out"] is out
    assert impl._gate_done is True
    assert out.shape == (16, 32, 64)


def test_load_flydsl_entry_uses_public_router(stack, monkeypatch):
    fly = stack["muse_flydsl_attn"]
    fake = types.ModuleType("aiter.ops.unified_attention")

    def unified_attention():
        return None

    fake.unified_attention = unified_attention
    monkeypatch.setitem(sys.modules, "aiter.ops.unified_attention", fake)
    assert fly.load_flydsl_entry() is unified_attention


def test_covered_paths_raise_without_fallback_in_auto(stack, monkeypatch):
    fly = stack["muse_flydsl_attn"]
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)

    # auto SW verify: router unavailable -> raise, legacy driver not called.
    impl = _make_impl(stack, backend="auto", entry=None, sliding_window=2048)
    with pytest.raises(fly.FlydslDeclined, match="unavailable"):
        _run_impl(impl, _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64))
    assert driver_record == []

    # auto SW verify: router returns None (declined) -> raise, no fallback.
    entry_record = []
    entry_none = _fake_flydsl_entry(entry_record, returns_out=False)
    impl = _make_impl(stack, backend="auto", entry=entry_none, sliding_window=2048)
    with pytest.raises(fly.FlydslDeclined, match="declined the call"):
        _run_impl(impl, _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64))
    assert len(entry_record) == 1 and driver_record == []

    # auto prefill: router unavailable -> raise, no Triton fallback.
    impl = _make_impl(stack, backend="auto", entry=None, sliding_window=-1)
    io = _muse_io(num_seqs=2, q_len=16, max_seqlen_k=64)
    io[-1].context.is_prefill = True
    with pytest.raises(fly.FlydslDeclined, match="unavailable"):
        _run_impl(impl, io)
    assert driver_record == []

    # auto mixed batch (max_seqlen_q=16 but total_q=16 != 2*16 rows): goes
    # through the router with gate fused, not balanced/legacy.
    entry_record.clear()
    entry = _fake_flydsl_entry(entry_record)
    balanced = stack["muse_balanced_attn"]
    monkeypatch.setattr(
        balanced,
        "balanced_verify_attention",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("mixed batch must not use balanced")
        ),
    )
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=-1)
    io = _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True)
    io[-1].attn_metadata.max_seqlen_q = 16
    out = _run_impl(impl, io)
    assert len(entry_record) == 1 and driver_record == []
    assert entry_record[0]["backend"] == "flydsl"
    assert entry_record[0]["output_gate"] is io[7]
    assert impl._gate_done is True
    assert out.shape == (16, 32, 64)


def test_router_runtime_decline_wrapped_as_flydsl_declined(stack, monkeypatch):
    """The public router's own decline is a RuntimeError; the adapter wraps it
    into FlydslDeclined preserving the message and never falls back."""
    fly = stack["muse_flydsl_attn"]
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    base = _fake_flydsl_entry([])
    message = (
        "FlyDSL unified_attention backend is unavailable or does not support "
        "this configuration"
    )

    @functools.wraps(base)
    def router(*args, **kwargs):
        raise RuntimeError(message)

    assert fly.flydsl_supports(router, with_gate=True)
    impl = _make_impl(stack, backend="auto", entry=router, sliding_window=2048)
    with pytest.raises(
        fly.FlydslDeclined, match="router declined the Muse call"
    ) as excinfo:
        _run_impl(impl, _muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True))
    assert message in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert driver_record == [] and impl._gate_done is False


def test_production_gate_tail_view_stride4608_through_router(stack, monkeypatch):
    """Production gate is the projected-tensor tail view [T, 4608][:, 2560:4608]
    with row stride 4608; it must pass the precheck and reach the router intact."""
    fly = stack["muse_flydsl_attn"]
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    record = []
    entry = _fake_flydsl_entry(record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = list(_muse_io(num_seqs=2, q_len=8, max_seqlen_k=64, with_gate=True, page=16))
    tokens = io[0].shape[0]
    projected = torch.full((tokens, 4608), float("nan"), dtype=torch.bfloat16)
    projected[:, 2560:4608].zero_()
    gate_view = projected[:, 2560:4608]
    assert gate_view.shape == (tokens, 2048)
    assert gate_view.stride() == (4608, 1)
    io[7] = gate_view

    out = _run_impl(impl, tuple(io))

    assert len(record) == 1 and driver_record == []
    call = record[0]
    assert call["output_gate"] is gate_view
    assert call["output_gate"].stride() == (4608, 1)
    assert call["output_gate_norm_eps"] == 1e-6
    assert call["backend"] == "flydsl"
    assert impl._gate_done is True
    assert out.shape == (tokens, 32, 64)

    # The precheck accepts the same production stride-4608 gate view.
    meta = io[8].attn_metadata
    assert (
        fly.flydsl_decline_reason(
            entry,
            q=torch.zeros((tokens, 32, 64), dtype=torch.float8_e4m3fn),
            k=io[3],
            v=io[4],
            out=torch.zeros((tokens, 32, 64), dtype=torch.bfloat16),
            cu_seqlens_q=meta.cu_seqlens_q,
            max_seqlen_q=8,
            seqused_k=meta.context_lens,
            max_seqlen_k=64,
            softmax_scale=0.125,
            window_size=(2047, 0),
            block_table=meta.page_tables,
            k_descale=io[5],
            v_descale=io[6],
            sinks=None,
            gate=gate_view,
            gate_norm_eps=1e-6,
        )
        is None
    )


def test_cold_capture_split_workspace_decline_is_fail_loud(stack, monkeypatch):
    """C1 ATT-SPLITKV-WORKSPACE-CAPTURE contract: a split-KV router call with
    no prewarmed same-stream workspace declines (returns None) inside capture;
    ATOM must raise FlydslDeclined and never fall back to Triton/Gluon."""
    fly = stack["muse_flydsl_attn"]
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    record = []
    entry = _fake_flydsl_entry(record, returns_out=False)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(num_seqs=8, q_len=8, max_seqlen_k=64, with_gate=True)
    with pytest.raises(fly.FlydslDeclined, match="declined the call"):
        _run_impl(impl, io)
    assert len(record) == 1 and driver_record == []
    call = record[0]
    assert call["backend"] == "flydsl"
    # ATOM leaves split-KV segments/workspace to the public router.
    assert call["segments"] is None and call["partials"] is None
    assert impl._gate_done is False


def test_tp8_geometry_through_public_router(stack, monkeypatch):
    entry_record = []
    driver_record = []
    _patch_legacy_driver(monkeypatch, driver_record, with_norm_eps=True)
    entry = _fake_flydsl_entry(entry_record)
    impl = _make_impl(stack, backend="auto", entry=entry, sliding_window=2048)
    io = _muse_io(
        num_seqs=2,
        q_len=8,
        max_seqlen_k=64,
        with_gate=True,
        page=16,
        heads=16,
        kv_heads=2,
    )
    _q, _k, _v, k_cache, v_cache, _k_scale, _v_scale, gate, _fwd_ctx = io
    assert tuple(k_cache.shape) == (2, 2, 4, 16, 16)
    assert tuple(v_cache.shape) == (2, 2, 1, 64, 16)

    out = _run_impl(impl, io)

    assert len(entry_record) == 1 and driver_record == []
    call = entry_record[0]
    assert call["backend"] == "flydsl"
    assert call["q"].shape == (16, 16, 64)
    assert call["output_gate"] is gate
    assert tuple(gate.shape) == (16, 1024)
    assert call["output_gate_norm_eps"] == 1e-6
    assert impl._gate_done is True
    assert out.shape == (16, 16, 64)

    # TP8 gate width mismatch is rejected by the adapter.
    entry = _fake_flydsl_entry([])
    args = {
        "q": torch.zeros((16, 16, 64), dtype=torch.float8_e4m3fn),
        "k": torch.zeros((2, 2, 4, 16, 16), dtype=torch.float8_e4m3fn),
        "v": torch.zeros((2, 2, 1, 64, 16), dtype=torch.float8_e4m3fn),
        "out": torch.zeros((16, 16, 64), dtype=torch.bfloat16),
        "cu_seqlens_q": torch.tensor([0, 8, 16], dtype=torch.int32),
        "max_seqlen_q": 8,
        "seqused_k": torch.tensor([64, 64], dtype=torch.int32),
        "max_seqlen_k": 64,
        "softmax_scale": 0.125,
        "window_size": (2047, 0),
        "block_table": torch.zeros((2, 4), dtype=torch.int32),
        "k_descale": torch.ones(1, dtype=torch.float32),
        "v_descale": torch.ones(1, dtype=torch.float32),
        "sinks": None,
        "gate": torch.zeros((16, 2048), dtype=torch.bfloat16),
        "gate_norm_eps": 1e-6,
    }
    assert "output_gate must be [tokens, 1024]" in (fly_decline(stack, entry, args))


def fly_decline(stack, entry, args):
    return stack["muse_flydsl_attn"].flydsl_decline_reason(entry, **args)


def test_route_declaration_marker(stack):
    fly = stack["muse_flydsl_attn"]
    entry = _fake_flydsl_entry([])
    messages = []
    logger = SimpleNamespace(info=lambda fmt, *args: messages.append(fmt % args))

    def impls(n, backend, entry_):
        return [
            SimpleNamespace(attn_backend=backend, _flydsl_entry=entry_)
            for _ in range(n)
        ]

    fly.log_attention_routes(impls(62, "auto", entry), logger=logger)
    assert messages[-1] == (
        "FlyDSL Muse attention routes: prefill=flydsl sw_verify_q8=flydsl "
        "mixed=flydsl full_verify_q8=flydsl pure_decode_q1=dev_legacy "
        "draft_d128=dev_legacy fallback=0"
    )

    fly.log_attention_routes(impls(62, "flydsl", entry), logger=logger)
    assert messages[-1] == (
        "FlyDSL Muse attention routes: prefill=flydsl sw_verify_q8=flydsl "
        "mixed=flydsl full_verify_q8=flydsl pure_decode_q1=dev_legacy "
        "draft_d128=dev_legacy fallback=0"
    )

    fly.log_attention_routes(impls(62, "legacy", entry), logger=logger)
    assert messages[-1] == (
        "FlyDSL Muse attention routes: prefill=dev_legacy sw_verify_q8=dev_legacy "
        "mixed=dev_legacy full_verify_q8=dev_legacy pure_decode_q1=dev_legacy "
        "draft_d128=dev_legacy fallback=0"
    )

    fly.log_attention_routes([None, object()], logger=logger)
    assert len(messages) == 3


def test_narrow_block_table_reason_in_decline_rules(stack):
    fly = stack["muse_flydsl_attn"]
    entry = _fake_flydsl_entry([])
    args = {
        "q": torch.zeros((16, 32, 64), dtype=torch.float8_e4m3fn),
        "k": torch.zeros((2, 4, 4, 16, 16), dtype=torch.float8_e4m3fn),
        "v": torch.zeros((2, 4, 1, 64, 16), dtype=torch.float8_e4m3fn),
        "out": torch.zeros((16, 32, 64), dtype=torch.bfloat16),
        "cu_seqlens_q": torch.tensor([0, 8, 16], dtype=torch.int32),
        "max_seqlen_q": 8,
        "seqused_k": torch.tensor([65, 64], dtype=torch.int32),
        "max_seqlen_k": 65,
        "softmax_scale": 0.125,
        "window_size": (2047, 0),
        "block_table": torch.zeros((2, 4), dtype=torch.int32),
        "k_descale": torch.ones(1, dtype=torch.float32),
        "v_descale": torch.ones(1, dtype=torch.float32),
        "sinks": None,
        "gate": None,
    }
    # 4 pages * 16 = 64 < 65: decline.
    assert "block_table has 4 pages of 16 tokens (64 tokens)" in (
        fly.flydsl_decline_reason(entry, **args)
    )
    # 5 pages * 16 = 80 >= 65: accepted.
    args["block_table"] = torch.zeros((2, 5), dtype=torch.int32)
    assert fly.flydsl_decline_reason(entry, **args) is None
