# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU smoke coverage for the Muse gfx950 FP8 attention stack.

Imports every module of the stack against the AITER/Triton stand-ins on a CPU
host (the real kernels on a GPU host) and pins the pure-Python dispatch
helpers: the FP8 projection row window and the launcher-config hooks of the
sliding-window verify reduce and the draft KV split.
"""

import importlib
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

MODULES = (
    "atom.models.muse_fixed_fp8",
    "atom.models.muse_gluon",
    "atom.models.muse_triton",
    "atom.models.muse_balanced_attn",
    "atom.models.muse_qkvg",
    "atom.models.muse_k1_store",
    "atom.models.muse_attn_reduce_tune",
    "atom.models.muse_attn_split_tune",
)


@pytest.fixture(scope="module")
def stack():
    with atom_without_aiter() as load:
        # The stand-in serves `aiter.ops.triton.utils.types.e4m3_dtype` as a
        # mock; the kernels size `torch.finfo` from it at import time.
        types = importlib.import_module("aiter.ops.triton.utils.types")
        if str(getattr(types, "__file__", "")).startswith("<test stub"):
            types.e4m3_dtype = torch.float8_e4m3fn
        yield {name.rsplit(".", 1)[1]: load(name) for name in MODULES}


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
