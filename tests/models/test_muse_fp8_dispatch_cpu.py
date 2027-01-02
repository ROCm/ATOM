# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""What the Muse FP8 attention stack hands to its kernels, and when: the launcher-config
hooks, the cache write / read paths of `MuseFixedFp8Attention`, the launch of the
balanced verify attention and the FP8 projection.  The GPU kernels the code launches
are recorders (the attention kernels need a GPU); the cache writes and the projection's
encoder run on the CPU interpreter and are compared with element-wise references.
"""

import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch
import triton_cpu_emulator as emu
from muse_cpu_stack import (
    e4m3_decode,
    e4m3_round,
    empty_kv_caches,
    expected_kv_cache,
    muse_stack,
)


@pytest.fixture(scope="module")
def stack():
    with muse_stack() as modules:
        yield modules


@pytest.fixture
def fixed(stack, monkeypatch):
    module = stack["fixed_fp8"]
    emu.emulate(
        monkeypatch,
        module,
        "_encode_rows",
        "_encode_rows_packed",
        "_scatter_bytes",
        "_muse_verify_qkv_store",
    )
    return module


# ---- launcher-config hooks ---------------------------------------------------------


def hooked(install, base_config):
    """Install a hook over ``base_config`` the way the driver's globals are patched and
    return (wrapped, bindings)."""
    bindings = {"get_unified_attention_config": base_config}
    install(bindings)
    return bindings["get_unified_attention_config"], bindings


def params(**override):
    """Call parameters of a sliding-window q_len-8 verify of a Muse target layer."""
    base = {
        "sliding_window": 2048,
        "all_decode": False,
        "max_seqlen_q": 8,
        "max_seqlen_k": 4096,
        "head_size": 64,
        "num_kv_heads": 4,
        "shuffled_kv_cache": True,
        "q_dtype": torch.float8_e4m3fn,
        "kv_cache_dtype": torch.float8_e4m3fn,
        "num_seqs": 8,
        "block_size": 64,
    }
    base.update(override)
    return SimpleNamespace(**base)


def draft_params(**override):
    """The DSpark draft block read: one query row, a bf16 plain pool, 128-wide heads."""
    base = {
        "all_decode": True,
        "max_seqlen_q": 1,
        "max_seqlen_k": 2048,
        "head_size": 128,
        "num_kv_heads": 2,
        "shuffled_kv_cache": False,
        "q_dtype": torch.bfloat16,
        "kv_cache_dtype": torch.bfloat16,
        "num_seqs": 3,
    }
    base.update(override)
    return params(**base)


REDUCE_GUARD_FLIPS = [
    {"sliding_window": 0},
    {"all_decode": True},
    {"max_seqlen_q": 7},
    {"max_seqlen_q": 16},
    {"head_size": 128},
    {"num_kv_heads": 8},
    {"shuffled_kv_cache": False},
]


@pytest.mark.parametrize("flip", [{}] + REDUCE_GUARD_FLIPS, ids=str)
def test_reduce_hook_retunes_only_the_sliding_window_verify_reduce(stack, flip):
    tune = stack["attn_reduce_tune"]
    inner = {"num_warps": 4, "BLOCK": 8}
    wrapped, _ = hooked(tune.install_muse_reduce_tune, lambda *a, **k: inner)
    got = wrapped("reduce", params(**flip), backend="triton")
    assert got["BLOCK"] == 8
    assert got["num_warps"] == (4 if flip else 1)
    assert inner == {"num_warps": 4, "BLOCK": 8}  # the driver's own dict is not touched


@pytest.mark.parametrize(
    "name,backend", [("kv_split", "triton"), ("attn_3d", "triton"), ("reduce", "gluon")]
)
def test_reduce_hook_leaves_other_configs_alone(stack, name, backend):
    tune = stack["attn_reduce_tune"]
    inner = {"num_warps": 4}
    wrapped, _ = hooked(tune.install_muse_reduce_tune, lambda *a, **k: inner)
    assert wrapped(name, params(), backend=backend) is inner


def test_reduce_hook_tolerates_params_without_a_shuffled_flag(stack):
    tune = stack["attn_reduce_tune"]
    wrapped, _ = hooked(tune.install_muse_reduce_tune, lambda *a, **k: {"num_warps": 4})
    flagless = params()
    del flagless.shuffled_kv_cache
    assert wrapped("reduce", flagless, backend="triton")["num_warps"] == 4


def test_reduce_hook_passes_the_arguments_through_to_the_driver(stack):
    tune = stack["attn_reduce_tune"]
    seen = []

    def base(name, p, backend="triton", arch=None):
        seen.append((name, p, backend, arch))
        return {}

    wrapped, _ = hooked(tune.install_muse_reduce_tune, base)
    p = params()
    wrapped("reduce", p, backend="triton", arch="gfx950")
    assert seen == [("reduce", p, "triton", "gfx950")]


DRAFT_GUARD_FLIPS = [
    {"all_decode": False},
    {"max_seqlen_q": 2},
    {"sliding_window": 0},
    {"head_size": 64},
    {"q_dtype": torch.float32, "kv_cache_dtype": torch.float32},
    {"kv_cache_dtype": torch.float8_e4m3fn},
    {"shuffled_kv_cache": True},
]


@pytest.mark.parametrize("flip", [{}] + DRAFT_GUARD_FLIPS, ids=str)
def test_draft_split_hook_acts_only_on_the_draft_read(stack, flip):
    split = stack["attn_split_tune"]
    inner = {"TILE_SIZE": 64, "NUM_SEGMENTS": 1, "MFMA_DIM": 32}
    wrapped, _ = hooked(split.install_muse_draft_split, lambda *a, **k: inner)
    got = wrapped("kv_split", draft_params(**flip), backend="gluon")
    assert got["NUM_SEGMENTS"] == (1 if flip else 16)
    assert inner["NUM_SEGMENTS"] == 1  # the driver's dict is copied, not edited


@pytest.mark.parametrize(
    "num_seqs,segments",
    [(1, 16), (6, 16), (7, 8), (19, 8), (20, 4), (28, 4), (128, 4)],
)
def test_draft_split_hook_segment_tiers_follow_the_batch_width(
    stack, num_seqs, segments
):
    split = stack["attn_split_tune"]
    wrapped, _ = hooked(
        split.install_muse_draft_split,
        lambda *a, **k: {"TILE_SIZE": 64, "NUM_SEGMENTS": 1},
    )
    got = wrapped("kv_split", draft_params(num_seqs=num_seqs), backend="gluon")
    assert got["NUM_SEGMENTS"] == segments


@pytest.mark.parametrize(
    "max_seqlen_k,tile,segments",
    [
        (2048, 64, 16),  # 32 tiles: the tier's 16 fits
        (2048, 128, 16),  # 16 tiles: exactly the tier
        (1024, 128, 8),  # 8 tiles: capped below the tier
        (1024, 64, 16),
        (256, 64, 4),
        (128, 64, 2),
        (64, 64, 1),  # one tile: no split
        (65, 64, 2),
        (
            192,
            64,
            4,
        ),  # 3 tiles: the next power of two, which reduce_segments pads to anyway
        (1, 64, 1),
        (10_000, 64, 16),  # the window (2048 + 1 - 1 keys) bounds it, not the context
    ],
)
def test_draft_split_hook_caps_segments_by_the_tiles_in_the_window(
    stack, max_seqlen_k, tile, segments
):
    split = stack["attn_split_tune"]
    wrapped, _ = hooked(
        split.install_muse_draft_split,
        lambda *a, **k: {"TILE_SIZE": tile, "NUM_SEGMENTS": 1},
    )
    got = wrapped("kv_split", draft_params(max_seqlen_k=max_seqlen_k), backend="gluon")
    assert got["NUM_SEGMENTS"] == segments


@pytest.mark.parametrize(
    "window,tile,segments",
    [
        (64, 64, 1),  # a one-tile window: no split however long the context
        (128, 64, 2),
        (300, 64, 8),  # 5 tiles, the next power of two
        (1000, 64, 16),  # 16 tiles: the tier
        (4096, 64, 16),  # a window wider than the tier's reach
    ],
)
def test_draft_split_hook_caps_segments_by_the_window_not_the_context(
    stack, window, tile, segments
):
    split = stack["attn_split_tune"]
    wrapped, _ = hooked(
        split.install_muse_draft_split,
        lambda *a, **k: {"TILE_SIZE": tile, "NUM_SEGMENTS": 1},
    )
    got = wrapped(
        "kv_split",
        draft_params(sliding_window=window, max_seqlen_k=100_000),
        backend="gluon",
    )
    assert got["NUM_SEGMENTS"] == segments


@pytest.mark.parametrize(
    "q_len,window,max_seqlen_k,segments",
    [
        (8, 64, 100_000, 8),  # 64 + 8 - 1 = 71 keys: 5 tiles of 16, not the window's 4
        (1, 64, 100_000, 4),
        (8, 64, 40, 4),  # the context is shorter than the window: 40 keys, 3 tiles
        (8, 64, 20, 2),
    ],
)
def test_split_segments_counts_the_window_with_its_query_rows(
    stack, q_len, window, max_seqlen_k, segments
):
    split = stack["attn_split_tune"]
    got = split._split_segments(
        {"TILE_SIZE": 16},
        params(
            sliding_window=window,
            max_seqlen_q=q_len,
            max_seqlen_k=max_seqlen_k,
            num_seqs=3,
        ),
    )
    assert got == segments


def test_draft_split_hook_takes_the_tile_from_the_config_then_the_page_size(stack):
    split = stack["attn_split_tune"]
    # no TILE_SIZE in the config: the page size is the tile (4 tiles of 64 keys for 256 keys)
    wrapped, _ = hooked(
        split.install_muse_draft_split, lambda *a, **k: {"NUM_SEGMENTS": 1}
    )
    got = wrapped(
        "kv_split", draft_params(max_seqlen_k=256, block_size=64), backend="gluon"
    )
    assert got["NUM_SEGMENTS"] == 4
    # neither: 64
    got = wrapped(
        "kv_split", draft_params(max_seqlen_k=256, block_size=0), backend="gluon"
    )
    assert got["NUM_SEGMENTS"] == 4
    got = wrapped(
        "kv_split", draft_params(max_seqlen_k=256, block_size=128), backend="gluon"
    )
    assert got["NUM_SEGMENTS"] == 2


def test_draft_split_hook_sets_the_launch_knobs_of_the_3d_kernel(stack):
    split = stack["attn_split_tune"]
    inner = {"MFMA_DIM": 32, "NUM_BUFFERS": 4, "waves_per_eu": 4, "BLOCK_M": 16}
    wrapped, _ = hooked(split.install_muse_draft_split, lambda *a, **k: inner)
    got = wrapped("attn_3d", draft_params(), backend="gluon")
    assert (got["MFMA_DIM"], got["NUM_BUFFERS"], got["waves_per_eu"]) == (16, 2, 2)
    assert got["BLOCK_M"] == 16
    assert inner["MFMA_DIM"] == 32  # not edited in place
    # not the draft read, a triton launch, or another config: untouched
    assert wrapped("attn_3d", params(), backend="gluon") is inner
    assert wrapped("attn_3d", draft_params(), backend="triton") is inner
    assert wrapped("reduce", draft_params(), backend="gluon") is inner


def test_hooks_install_once_and_stack_in_the_order_the_installer_runs_them(
    stack, monkeypatch
):
    fixed = stack["fixed_fp8"]

    def base(*args, **kwargs):
        return {}

    bindings = {"get_unified_attention_config": base}
    fixed._install_long_context_verify_split(bindings)
    first = bindings["get_unified_attention_config"]
    fixed._install_long_context_verify_split(bindings)
    assert bindings["get_unified_attention_config"] is first and first._original is base
    stack["attn_reduce_tune"].install_muse_reduce_tune(bindings)
    stack["attn_split_tune"].install_muse_draft_split(bindings)
    outer = bindings["get_unified_attention_config"]
    assert outer._muse_draft_split and outer._inner._muse_reduce_tune
    assert outer._inner._inner is first


@pytest.mark.parametrize(
    "num_seqs,default,want",
    [
        (1, 3, 3),
        (4, 2, 2),  # up to 4 sequences keep the driver's count
        (5, 2, 8),
        (9, 2, 8),
        (10, 2, 4),
        (16, 2, 4),
        (17, 2, 2),
        (128, 64, 2),
    ],
)
def test_swa_verify_segments_by_batch_width(stack, num_seqs, default, want):
    assert stack["fixed_fp8"]._swa_verify_segments(num_seqs, default) == want


def long_ctx_hook(stack, config):
    fixed = stack["fixed_fp8"]
    wrapped, _ = hooked(
        fixed._install_long_context_verify_split, lambda *a, **k: dict(config)
    )
    return wrapped


FULL_VERIFY = {"sliding_window": 0, "num_seqs": 7}


@pytest.mark.parametrize(
    "flip",
    [{}]
    + [
        {"sliding_window": 2048},
        {"all_decode": True},
        {"max_seqlen_q": 4},
        {"num_seqs": 1},
        {"head_size": 128},
        {"num_kv_heads": 8},
    ],
    ids=str,
)
def test_long_context_split_applies_to_the_full_layer_verify_only(stack, flip):
    wrapped = long_ctx_hook(
        stack, {"NUM_SEGMENTS": 8, "waves_per_eu": 4, "TILE_SIZE": 64}
    )
    p = params(**{**FULL_VERIFY, **flip})
    split = wrapped("kv_split", p, backend="gluon")
    attn = wrapped("attn_3d", p, backend="gluon")
    assert split["NUM_SEGMENTS"] == (8 if flip else 64)
    assert attn["waves_per_eu"] == (4 if flip else 3)
    assert split["TILE_SIZE"] == 64  # nothing else of the config moves


def test_long_context_split_starts_at_two_sequences(stack):
    wrapped = long_ctx_hook(stack, {"NUM_SEGMENTS": 8})
    assert (
        wrapped("kv_split", params(sliding_window=0, num_seqs=2), backend="gluon")[
            "NUM_SEGMENTS"
        ]
        == 64
    )
    assert (
        wrapped("kv_split", params(sliding_window=0, num_seqs=1), backend="gluon")[
            "NUM_SEGMENTS"
        ]
        == 8
    )


def test_long_context_split_never_splits_a_single_segment_launch_and_never_shrinks(
    stack,
):
    p = params(**FULL_VERIFY)
    assert (
        long_ctx_hook(stack, {"NUM_SEGMENTS": 1})("kv_split", p, backend="gluon")[
            "NUM_SEGMENTS"
        ]
        == 1
    )
    assert (
        long_ctx_hook(stack, {"NUM_SEGMENTS": 128})("kv_split", p, backend="gluon")[
            "NUM_SEGMENTS"
        ]
        == 128
    )
    # a triton launch is left to the driver
    assert (
        long_ctx_hook(stack, {"NUM_SEGMENTS": 8})("kv_split", p, backend="triton")[
            "NUM_SEGMENTS"
        ]
        == 8
    )


@pytest.mark.parametrize(
    "flip,applies",
    [
        ({}, True),
        ({"shuffled_kv_cache": False}, False),
        ({"all_decode": True}, False),
        ({"max_seqlen_q": 1}, False),
        ({"head_size": 128}, False),
        ({"num_kv_heads": 8}, False),
        ({"sliding_window": 0}, False),  # that is the full-attention branch
    ],
    ids=str,
)
def test_sliding_window_verify_kv_split_by_batch_width(stack, flip, applies):
    wrapped = long_ctx_hook(stack, {"NUM_SEGMENTS": 1})
    got = wrapped("kv_split", params(num_seqs=12, **flip), backend="gluon")
    assert got["NUM_SEGMENTS"] == (4 if applies else 1)


def test_sliding_window_verify_leaves_the_3d_kernel_config_alone(stack):
    wrapped = long_ctx_hook(stack, {"NUM_SEGMENTS": 1})
    assert "waves_per_eu" not in wrapped(
        "attn_3d", params(num_seqs=12), backend="gluon"
    )


# ---- cache layout identities -----------------------------------------------------------


def test_unit_scale_layouts_carry_no_scales_and_the_swa_one_a_pool_of_its_own(stack):
    fixed = stack["fixed_fp8"]
    plain, swa = fixed.MuseUnitScaleLayout, fixed.MuseSwaUnitScaleLayout
    assert plain.tag != swa.tag and issubclass(swa, plain)
    assert plain.scale_fields(plain, 62, 8192, 4) == []
    assert swa.scale_fields(swa, 62, 8192, 4) == []
    assert getattr(plain, "swa_pool", False) is False and swa.swa_pool is True


# ---- block table expansion -------------------------------------------------------------


@pytest.fixture
def atom_config(monkeypatch):
    def pin(block_size):
        monkeypatch.setattr(
            importlib.import_module("atom.config"),
            "get_current_atom_config",
            lambda: SimpleNamespace(kv_cache_block_size=block_size),
        )

    return pin


def test_expand_on_the_fly_turns_scheduler_blocks_into_kernel_pages(fixed, atom_config):
    k_cache, _, _, _ = empty_kv_caches(2, 4, 64, 16)  # 16-token kernel pages
    atom_config(64)  # 64-token scheduler blocks: 4 kernel pages each
    meta = SimpleNamespace(
        block_tables=torch.tensor([[3, 5], [0, 7]], dtype=torch.int32)
    )
    got = fixed._expand_on_the_fly(meta, k_cache)
    want = [
        [4 * b + i for b in row for i in range(4)] for row in meta.block_tables.tolist()
    ]
    assert got.tolist() == want and got.dtype == torch.int32
    atom_config(16)  # one page a block: the table as it is
    assert fixed._expand_on_the_fly(meta, k_cache) is meta.block_tables


# ---- MuseFixedFp8Attention: the cache write -----------------------------------------------

LAYER = 3
KV_HEADS, Q_HEADS, DIM = 4, 32, 64


def attention(
    fixed, *, swa_hybrid=False, sliding_window=0, fused=False, rotary_emb=None
):
    """An attention layer without its AITER-side constructor: the attributes the
    cache write and read paths use."""
    layer = object.__new__(fixed.MuseFixedFp8Attention)
    layer.layer_num = LAYER
    layer.swa_hybrid = swa_hybrid
    layer.sliding_window = sliding_window
    layer.fused_prologue = fused
    layer.uses_flydsl_prologue_store = False
    layer._prologue_store_key = None
    layer._prologue_store_plan = None
    layer.muse_q_scale = 0.125 if fused else None
    layer.muse_norm_eps = 1e-6
    layer.rotary_emb = rotary_emb
    layer._pa_decode_bf16_asm_scale = torch.ones(1)
    layer.scale = 0.125
    layer.sinks = None
    layer.attn_backend = "legacy"
    layer._flydsl_entry = None
    layer._gate, layer._gate_done = None, False
    return layer


def forward_context(caches, *, prefill, slots, max_seqlen_q=8, **meta):
    k_cache, v_cache = caches
    return SimpleNamespace(
        context=SimpleNamespace(
            is_prefill=prefill, scheduled_bs=meta.pop("scheduled_bs", 0)
        ),
        kv_cache_data={
            f"layer_{LAYER}": SimpleNamespace(
                k_cache=k_cache, v_cache=v_cache, k_scale=None, v_scale=None
            )
        },
        attn_metadata=SimpleNamespace(
            slot_mapping=slots,
            max_seqlen_q=max_seqlen_q,
            is_mixed=meta.pop("is_mixed", False),
            **meta,
        ),
    )


def qkv_inputs(rows, seed, q_heads=Q_HEADS):
    generator = torch.Generator().manual_seed(seed)
    q = (torch.randn(rows, q_heads, DIM, generator=generator) * 2).to(torch.bfloat16)
    k = (torch.randn(rows, KV_HEADS, DIM, generator=generator) * 2).to(torch.bfloat16)
    v = (torch.randn(rows, KV_HEADS, DIM, generator=generator) * 2).to(torch.bfloat16)
    return q, k, v


PAGE = 32
POOL_BLOCKS = 5  # 160 slots


def run_write(
    fixed, rows, *, prefill, max_seqlen_q=8, slots=None, q_heads=Q_HEADS, **layer
):
    """``rope_cache`` on random inputs; returns (result, (q, k, v), (k_cache, v_cache,
    k_shape, v_shape), slots)."""
    pool_blocks = max(POOL_BLOCKS, (rows + PAGE - 1) // PAGE + 1)
    while (pool_blocks * PAGE) % 3 == 0:  # keep the step-3 slot walk unique
        pool_blocks += 1
    caches = empty_kv_caches(pool_blocks, KV_HEADS, DIM, PAGE)
    if slots is None:  # scattered, distinct (3 is coprime to the pool's slots)
        slots = (torch.arange(rows, dtype=torch.int64) * 3 + 1) % (pool_blocks * PAGE)
    q, k, v = qkv_inputs(rows, seed=rows + 7, q_heads=q_heads)
    ctx = forward_context(
        caches[:2], prefill=prefill, slots=slots, max_seqlen_q=max_seqlen_q
    )
    out = attention(fixed, **layer).rope_cache(q, k, v, None, None, ctx)
    return out, (q, k, v), caches, slots


def test_verify_batch_writes_k_v_and_returns_e4m3_q(fixed):
    out, (q, k, v), (k_cache, v_cache, k_shape, v_shape), slots = run_write(
        fixed, 16, prefill=False
    )
    q8, k_ret, v_ret, k_out, v_out, scale_k, scale_v = out
    assert q8.dtype == torch.float8_e4m3fn and q8.shape == q.shape
    assert torch.equal(q8.view(torch.uint8), e4m3_round(q.float()))
    assert k_ret is k and v_ret is v and k_out is k_cache and v_out is v_cache
    assert scale_k is scale_v and scale_k.numel() == 1
    want_k, want_v = expected_kv_cache(
        e4m3_round(k.float()), e4m3_round(v.float()), slots, k_shape, v_shape
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)


def test_verify_batch_skips_the_rows_of_a_negative_slot(fixed):
    slots = torch.tensor([5, -1, 40, -1, 9, 70, 71, 72], dtype=torch.int64)
    out, (_q, k, v), (k_cache, v_cache, k_shape, v_shape), _ = run_write(
        fixed, 8, prefill=False, slots=slots
    )
    want_k, want_v = expected_kv_cache(
        e4m3_round(k.float()), e4m3_round(v.float()), slots, k_shape, v_shape
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)
    assert out[0].dtype == torch.float8_e4m3fn  # all rows of q are encoded regardless


@pytest.mark.parametrize(
    "case",
    [
        {"prefill": True, "rows": 16},
        {"prefill": False, "rows": 16, "max_seqlen_q": 4},
        {"prefill": False, "rows": 513},
        {"prefill": False, "rows": 16, "q_heads": 16},
    ],
    ids=["prefill", "q_len_4", "513_rows", "16_q_heads"],
)
def test_other_batches_write_k_v_and_return_q_unencoded(fixed, case):
    out, (q, k, v), (k_cache, v_cache, k_shape, v_shape), slots = run_write(
        fixed, **case
    )
    q_out, k_ret, v_ret, *_ = out
    assert (
        q_out is q and k_ret is k and v_ret is v
    )  # the prefill / other read takes bf16 q
    want_k, want_v = expected_kv_cache(
        e4m3_round(k.float()), e4m3_round(v.float()), slots, k_shape, v_shape
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)


def test_sliding_window_hybrid_layer_writes_through_the_swa_slots(fixed):
    rows = 8
    k_cache, v_cache, k_shape, v_shape = empty_kv_caches(3, KV_HEADS, DIM, PAGE)
    main_slots = torch.arange(rows, dtype=torch.int64)
    swa_slots = torch.tensor([90, 3, 17, 18, 50, 51, 52, 53], dtype=torch.int64)
    q, k, v = qkv_inputs(rows, seed=5)
    ctx = forward_context(
        (k_cache, v_cache), prefill=False, slots=main_slots, slot_mapping_swa=swa_slots
    )
    attention(fixed, swa_hybrid=True, sliding_window=2048).rope_cache(
        q, k, v, None, None, ctx
    )
    want_k, want_v = expected_kv_cache(
        e4m3_round(k.float()), e4m3_round(v.float()), swa_slots, k_shape, v_shape
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)


def test_sliding_window_hybrid_layer_without_swa_slots_writes_nothing(fixed):
    k_cache, v_cache, _, _ = empty_kv_caches(3, KV_HEADS, DIM, PAGE)
    q, k, v = qkv_inputs(8, seed=6)
    ctx = forward_context((k_cache, v_cache), prefill=False, slots=torch.arange(8))
    attention(fixed, swa_hybrid=True, sliding_window=2048).rope_cache(
        q, k, v, None, None, ctx
    )
    assert bool((k_cache.view(torch.uint8) == 0x55).all())
    assert bool((v_cache.view(torch.uint8) == 0x55).all())


def test_fused_prologue_verify_hands_the_raw_projection_to_the_bound_store(
    fixed, stack, monkeypatch
):
    calls, binds = [], []
    q_back = torch.zeros(8, Q_HEADS, DIM, dtype=torch.float8_e4m3fn)

    class FakePlan:
        def accepts(self, qkv, position, slots):
            calls.append(("accepts", position, slots))
            return True

        def __call__(self, qkv, position, cos, sin, scale, eps, slots):
            calls.append((qkv, position, cos, sin, scale, eps, slots))
            return q_back

    def fake_bind(k_cache, v_cache, rope, k1, bound_qkv, bound_cos, bound_sin):
        binds.append((k_cache, v_cache, rope, k1))
        assert bound_qkv.shape[1] >= (Q_HEADS + 2 * KV_HEADS) * DIM
        assert (bound_cos is None) == (not rope) and (bound_sin is None) == (not rope)
        return FakePlan()

    monkeypatch.setattr(stack["k1_store"], "bind_prologue_store", fake_bind)
    k_cache, v_cache, _, _ = empty_kv_caches(3, KV_HEADS, DIM, PAGE)
    cos = torch.randn(128, 1, 32).to(torch.bfloat16)
    sin = torch.randn(128, 1, 32).to(torch.bfloat16)
    rotary = SimpleNamespace(cos_cache=cos, sin_cache=sin)
    q, k, v = qkv_inputs(8, seed=9)
    qkv = torch.zeros(8, (Q_HEADS + 2 * KV_HEADS) * DIM, dtype=torch.bfloat16)
    position = torch.arange(8)
    slots = torch.arange(8, dtype=torch.int64)
    ctx = forward_context((k_cache, v_cache), prefill=False, slots=slots)
    layer = attention(fixed, fused=True, rotary_emb=rotary)
    q_out, k_ret, v_ret, k_out, v_out, scale_k, scale_v = layer.rope_cache(
        q, k, v, qkv, position, ctx
    )
    assert binds == [(k_cache, v_cache, True, False)]
    assert calls[0] == ("accepts", position, slots)
    c_qkv, c_pos, c_cos, c_sin, c_scale, c_eps, c_slots = calls[1]
    assert q_out is q_back and k_ret is k and v_ret is v
    assert c_qkv is qkv and c_pos is position and c_slots is slots
    assert c_cos.shape == (128, 32) and torch.equal(c_cos, cos.view(128, 32))
    assert c_sin.shape == (128, 32) and torch.equal(c_sin, sin.view(128, 32))
    assert (c_scale, c_eps) == (0.125, 1e-6)
    assert k_out is k_cache and v_out is v_cache
    assert scale_k is scale_v is layer._pa_decode_bf16_asm_scale
    assert layer._cache_format == "SHUFFLE"
    # nothing else wrote the cache: the bound store kernel does
    assert bool((k_cache.view(torch.uint8) == 0x55).all())


def test_plan_rebinds_layer_flag_and_mixed_prefill_gate(
    fixed, stack, monkeypatch, prologue_op
):
    ks = stack["k1_store"]
    binds, launches = [], []
    real_bind = ks.bind_prologue_store

    def counting_bind(*args):
        binds.append(args)
        return real_bind(*args)

    monkeypatch.setattr(ks, "bind_prologue_store", counting_bind)
    monkeypatch.setattr(
        ks, "_launch_triton_prologue_store", lambda *a: launches.append(a)
    )
    cos = torch.zeros(64, 1, 32, dtype=torch.bfloat16)
    sin = torch.zeros(64, 1, 32, dtype=torch.bfloat16)
    rotary = SimpleNamespace(cos_cache=cos, sin_cache=sin)
    q, k, v = qkv_inputs(8, seed=31)
    qkv, position = projection_rows(8, seed=32), torch.arange(8)
    slots = torch.arange(8, dtype=torch.int64)
    ca = empty_kv_caches(8, KV_HEADS, DIM, 64)
    cb = empty_kv_caches(8, KV_HEADS, DIM, 64)
    cache_a = SimpleNamespace(k_cache=ca[0], v_cache=ca[1])
    cache_b = SimpleNamespace(k_cache=cb[0], v_cache=cb[1])
    layer = attention(fixed, fused=True, rotary_emb=rotary)
    # mixed prefill keeps the op chain; plain prefill takes the bound store.
    for mixed, want_ops, want_packed in ((False, 0, 1), (True, 1, 1)):
        ctx = forward_context(
            ca[:2], prefill=True, slots=slots, scheduled_bs=1, is_mixed=mixed
        )
        layer.rope_cache(q, k, v, qkv, position, ctx)
        assert len(prologue_op) == want_ops and len(launches) == want_packed
    cos_v, sin_v = cos.view(64, 32), sin.view(64, 32)
    plan_a = layer._prologue_store_for(cache_a, qkv, cos_v, sin_v)
    assert plan_a is not None and plan_a.uses_flydsl is False and len(binds) == 1
    assert layer._prologue_store_for(cache_a, qkv, cos_v, sin_v) is plan_a
    plan_b = layer._prologue_store_for(cache_b, qkv, cos_v, sin_v)
    assert plan_b is not None and plan_b is not plan_a and len(binds) == 2
    layer.uses_flydsl_prologue_store = True
    layer._prologue_store_key = None
    plan_f = layer._prologue_store_for(cache_a, qkv, cos_v, sin_v)
    assert plan_f is not None and plan_f.uses_flydsl is True and len(binds) == 3


# ---- MuseFixedFp8Attention: the read ----------------------------------------------------------


@pytest.fixture
def driver(monkeypatch):
    """A stand-in ``aiter.ops.triton.unified_attention`` that records its call."""
    calls = []
    module = types.ModuleType("aiter.ops.triton.unified_attention")
    module.unified_attention = lambda **kwargs: calls.append(kwargs)
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.unified_attention", module)
    parent = sys.modules.get("aiter.ops.triton")
    if parent is not None:
        monkeypatch.setattr(parent, "unified_attention", module, raising=False)
    return calls


def read_context(*, prefill, rows, caches, **meta):
    """Metadata of a batch of ``rows`` query rows over 2 sequences (context lengths
    700 / 90) with the block / page tables a builder hands the attention."""
    scheduled = meta.pop("scheduled_bs", 2)
    base = {
        "cu_seqlens_q": torch.tensor([0, rows // 2, rows, rows], dtype=torch.int32),
        "context_lens": torch.tensor([700, 90, 5], dtype=torch.int32),
        "max_seqlen_k": 700,
        "block_tables": torch.tensor([[1, 2], [3, 4], [5, 6]], dtype=torch.int32),
        "page_tables": torch.tensor([[11, 12], [13, 14], [15, 16]], dtype=torch.int32),
    }
    base.update(meta)
    ctx = forward_context(caches, prefill=prefill, slots=torch.arange(rows), **base)
    ctx.context.scheduled_bs = scheduled
    return ctx


def read_inputs(rows):
    q, _, _ = qkv_inputs(rows, seed=rows)
    caches = empty_kv_caches(3, KV_HEADS, DIM, PAGE)
    return q, caches


def test_read_of_a_sliding_window_layer_goes_straight_to_unified_attention(
    fixed, driver
):
    q, (k_cache, v_cache, _, _) = read_inputs(16)
    ctx = read_context(prefill=False, rows=16, caches=(k_cache, v_cache))
    layer = attention(fixed, sliding_window=2048)
    layer._gate = torch.zeros(16, 2048, dtype=torch.bfloat16)
    out = layer._read_fp8_pages(q, None, None, k_cache, v_cache, None, None, ctx)
    (call,) = driver
    assert out.dtype == torch.bfloat16 and out.shape == q.shape
    assert call["out"] is out
    assert call["q"].dtype == torch.float8_e4m3fn
    assert torch.equal(
        call["q"].view(torch.uint8), q.to(torch.float8_e4m3fn).view(torch.uint8)
    )
    assert call["k"] is k_cache and call["v"] is v_cache
    meta = ctx.attn_metadata
    assert call["window_size"] == (2047, 0) and call["causal"] is True
    # the live sequences only: the decode batch's context_lens rows (3), no padding past them
    assert call["cu_seqlens_q"].tolist() == meta.cu_seqlens_q[:4].tolist()
    assert call["seqused_k"].tolist() == [700, 90, 5]
    assert call["block_table"].tolist() == meta.page_tables.tolist()
    assert (call["max_seqlen_q"], call["max_seqlen_k"]) == (8, 700)
    assert call["softmax_scale"] == 0.125 and call["shuffled_kv_cache"] is True
    assert "output_gate" not in call and "output_gate_norm_eps" not in call
    assert layer._gate_done is False


@pytest.mark.parametrize(
    "case",
    [
        {"prefill": True, "rows": 16},  # the fallback op gates prefill
        {"prefill": False, "rows": 16, "max_seqlen_q": 4},
        {"prefill": False, "rows": 129},
    ],
    ids=["prefill", "q_len_4", "129_rows"],
)
def test_read_leaves_the_gate_to_the_fallback_op_outside_a_verify_decode(
    fixed, driver, case
):
    rows = case.pop("rows")
    q, (k_cache, v_cache, _, _) = read_inputs(rows)
    ctx = read_context(rows=rows, caches=(k_cache, v_cache), scheduled_bs=2, **case)
    layer = attention(fixed, sliding_window=2048)
    layer._gate = torch.zeros(rows, 2048, dtype=torch.bfloat16)
    layer._read_fp8_pages(q, None, None, k_cache, v_cache, None, None, ctx)
    (call,) = driver
    assert "output_gate" not in call and layer._gate_done is False
    # a prefill counts its scheduled sequences, a decode its context lengths
    assert len(call["seqused_k"]) == (2 if case["prefill"] else 3)


def test_read_of_a_full_attention_verify_tries_the_balanced_kernel_first(
    fixed, stack, driver, monkeypatch
):
    seen = []

    def balanced(*args, **kwargs):
        seen.append((args, kwargs))
        return True

    monkeypatch.setattr(stack["balanced_attn"], "balanced_verify_attention", balanced)
    q, (k_cache, v_cache, _, _) = read_inputs(16)
    ctx = read_context(prefill=False, rows=16, caches=(k_cache, v_cache))
    layer = attention(fixed)
    layer._gate = gate = torch.zeros(16, 2048, dtype=torch.bfloat16)
    ks, vs = torch.ones(1), torch.ones(1)
    out = layer._read_fp8_pages(q, None, None, k_cache, v_cache, ks, vs, ctx)
    assert driver == [] and layer._gate_done is True and out.dtype == torch.bfloat16
    ((args, kwargs),) = seen
    (
        q8,
        k_arg,
        v_arg,
        out_arg,
        cu,
        lens,
        q_len,
        k_len,
        scale,
        window,
        table,
        ks_arg,
        vs_arg,
        sinks,
    ) = args
    assert q8.dtype == torch.float8_e4m3fn and k_arg is k_cache and v_arg is v_cache
    assert out_arg is out and cu.tolist() == ctx.attn_metadata.cu_seqlens_q[:4].tolist()
    assert lens.tolist() == [700, 90, 5] and (q_len, k_len, scale) == (8, 700, 0.125)
    assert window == (-1, -1) and table.shape == (3, 2)
    assert ks_arg is ks and vs_arg is vs and sinks is None
    assert kwargs == {"gate": gate, "gate_norm_eps": 1e-6}


def test_read_of_a_full_attention_prefill_never_tries_the_balanced_kernel(
    fixed, stack, driver, monkeypatch
):
    monkeypatch.setattr(
        stack["balanced_attn"],
        "balanced_verify_attention",
        lambda *a, **k: pytest.fail("balanced kernel on a prefill"),
    )
    q, (k_cache, v_cache, _, _) = read_inputs(16)
    ctx = read_context(prefill=True, rows=16, caches=(k_cache, v_cache))
    attention(fixed)._read_fp8_pages(q, None, None, k_cache, v_cache, None, None, ctx)
    assert len(driver) == 1 and driver[0]["window_size"] == (-1, -1)


def test_read_falls_back_to_unified_attention_when_the_balanced_kernel_declines(
    fixed, stack, driver, monkeypatch
):
    monkeypatch.setattr(
        stack["balanced_attn"], "balanced_verify_attention", lambda *a, **k: False
    )
    q, (k_cache, v_cache, _, _) = read_inputs(16)
    ctx = read_context(prefill=False, rows=16, caches=(k_cache, v_cache))
    layer = attention(fixed)
    layer._gate = torch.zeros(16, 2048, dtype=torch.bfloat16)
    layer._read_fp8_pages(q, None, None, k_cache, v_cache, None, None, ctx)
    assert len(driver) == 1 and "output_gate" not in driver[0]
    assert layer._gate_done is False


def test_read_expands_block_tables_when_the_metadata_has_no_page_tables(
    fixed, driver, atom_config
):
    q, (k_cache, v_cache, _, _) = read_inputs(16)  # 32-token kernel pages
    atom_config(64)  # scheduler blocks of 64 tokens: 2 kernel pages each
    ctx = read_context(prefill=True, rows=16, caches=(k_cache, v_cache))
    del ctx.attn_metadata.page_tables
    attention(fixed, sliding_window=2048)._read_fp8_pages(
        q, None, None, k_cache, v_cache, None, None, ctx
    )
    assert driver[0]["block_table"].tolist() == [[2, 3, 4, 5], [6, 7, 8, 9]]


def test_read_of_a_hybrid_sliding_window_layer_uses_its_pool_tables(
    fixed, driver, atom_config
):
    q, (k_cache, v_cache, _, _) = read_inputs(16)
    atom_config(32)
    ctx = read_context(
        prefill=False,
        rows=16,
        caches=(k_cache, v_cache),
        page_tables_swa=torch.tensor([[21, 22], [23, 24], [25, 26]], dtype=torch.int32),
    )
    layer = attention(fixed, swa_hybrid=True, sliding_window=2048)
    layer._read_fp8_pages(q, None, None, k_cache, v_cache, None, None, ctx)
    assert driver[0]["block_table"].tolist() == [[21, 22], [23, 24], [25, 26]]
    # without them the pool's scratch page: the scheduler's block ids do not index it
    del ctx.attn_metadata.page_tables_swa
    driver.clear()
    layer._read_fp8_pages(q, None, None, k_cache, v_cache, None, None, ctx)
    assert driver[0]["block_table"].tolist() == [[0, 0], [0, 0], [0, 0]]


def test_read_refuses_per_token_kv_scales(fixed, driver):
    q, (k_cache, v_cache, _, _) = read_inputs(16)
    ctx = read_context(prefill=False, rows=16, caches=(k_cache, v_cache))
    with pytest.raises(NotImplementedError, match="per-token KV scales"):
        attention(fixed)._read_fp8_pages(
            q, None, None, k_cache, v_cache, torch.ones(64), torch.ones(64), ctx
        )
    assert driver == []


# ---- the balanced verify launch ------------------------------------------------------------


class Recorder:
    """A kernel launcher: ``kernel[grid](**kwargs)`` is remembered."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.launches.append((grid, args, kwargs))

        return launch


def driver_module(
    monkeypatch,
    *,
    supported=True,
    tile=64,
    buffers=2,
    lds=163_840,
    blocks=0,
    block_m=16,
):
    """``aiter.ops.triton.attention.unified_attention`` with the symbols the balanced
    launch reads."""
    module = types.ModuleType("aiter.ops.triton.attention.unified_attention")
    module.unified_attention = types.FunctionType(
        (lambda: None).__code__, module.__dict__, "unified_attention"
    )

    class Params(SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

    tables = {
        "kv_split": {"TILE_SIZE": tile},
        "attn_3d": {
            "MFMA_DIM": 16,
            "BLOCK_M": block_m,
            "NUM_BUFFERS": buffers,
            "waves_per_eu": 2,
        },
    }
    namespace = module.unified_attention.__globals__
    namespace["get_unified_attention_config"] = lambda name, p, backend="triton": dict(
        tables[name]
    )
    namespace["_gfx950_gluon_supported"] = lambda p: supported
    namespace["_gfx950_split_params"] = lambda p: p
    module.DEVICE_ARCH = "gfx950"
    module._UAParams = Params
    module.get_num_sms = lambda: 256
    module._GFX950_LDS_BUDGET = lds
    module.max_addressable_bytes = lambda t: t.nelement() * t.element_size() + blocks
    monkeypatch.setitem(
        sys.modules, "aiter.ops.triton.attention.unified_attention", module
    )
    parent = sys.modules.get("aiter.ops.triton.attention")
    if parent is not None:
        monkeypatch.setattr(parent, "unified_attention", module, raising=False)
    return module


def balanced_call(stack, monkeypatch, *, seqs=3, window=(-1, -1), **driver_options):
    balanced, gluon = stack["balanced_attn"], stack["gluon"]
    main, reduce = Recorder(), Recorder()
    monkeypatch.setattr(gluon, "_unified_attention_gluon_kernel", main)
    monkeypatch.setattr(balanced, "_d1_reduce_kernel", reduce)
    monkeypatch.setattr(balanced, "triton", emu.triton)
    driver_module(monkeypatch, **driver_options)
    q = torch.zeros(seqs * 8, 32, 64, dtype=torch.float8_e4m3fn)
    k = torch.zeros(2, 4, 4, 64, 16, dtype=torch.float8_e4m3fn)
    out = torch.zeros(seqs * 8, q.shape[1], 64, dtype=torch.bfloat16)
    table = torch.zeros(seqs, 2, dtype=torch.int32)
    ran = balanced.balanced_verify_attention(
        q,
        k,
        k,
        out,
        torch.arange(seqs + 1, dtype=torch.int32) * 8,
        torch.full((seqs,), 100, dtype=torch.int32),
        8,
        100,
        0.125,
        window,
        table,
        None,
        None,
        None,
    )
    return ran, main, reduce, (q, k, out)


def test_balanced_launch_sizes_the_grid_the_scratch_and_both_kernels_alike(
    stack, monkeypatch
):
    ran, main, reduce, (_q, _k, _out) = balanced_call(stack, monkeypatch)
    assert ran is True
    ((grid, _, m),) = main.launches
    ((rgrid, _, r),) = reduce.launches
    # q is [tokens, 32 query heads, 64] over 4 KV heads: 8 query heads a KV head
    slots = max(896, 1024, 512) // 4 + 3
    assert grid == (4, slots) and rgrid == (24, 32)
    assert (
        m["BLOCK_M"] == 64
        and m["BLOCK_Q"] == 8
        and m["num_warps"] == 4
        and m["MFMA_DIM"] == 16
    )
    assert m["partial_acc_ptr"].numel() == slots * 4 * 64 * 64
    assert m["partial_m_ptr"].numel() == m["partial_l_ptr"].numel() == slots * 4 * 64
    # the reduce reads the plan the main kernel wrote: every constant of it equal
    for main_name, reduce_name in (
        ("BAL_TARGET", "TARGET"),
        ("BAL_TARGET_MID", "TARGET_MID"),
        ("BAL_TARGET_ONE", "TARGET_ONE"),
        ("BAL_MID_MAX_SEQS", "MID_MAX_SEQS"),
        ("BAL_MIN_TILES", "MIN_TILES"),
        ("TILE_SIZE", "TILE"),
        ("BLOCK_M", "BLOCK_M"),
        ("HEAD_SIZE", "HEAD"),
        ("NUM_KV_HEADS", "KVH"),
    ):
        assert m[main_name] == r[reduce_name], (main_name, reduce_name)
    assert (m["BAL_TARGET"], m["BAL_TARGET_MID"], m["BAL_TARGET_ONE"]) == (
        896,
        1024,
        512,
    )
    assert (m["BAL_MID_MAX_SEQS"], m["BAL_MIN_TILES"]) == (5, 8)
    assert (
        r["NQ"] == 8
        and r["Q_LEN"] == 8
        and r["GATE_EPS"] == 0.0
        and r["SEG_BLOCK"] == 32
    )
    # the reduce reads the partials the main kernel wrote
    assert m["partial_acc_ptr"] is reduce.launches[0][1][1]
    assert m["partial_m_ptr"] is reduce.launches[0][1][2]
    assert m["partial_l_ptr"] is reduce.launches[0][1][3]
    assert (
        m["BALANCED"] is True
        and m["SHUFFLED_KV_CACHE"] is True
        and m["KV_SHUFFLE_WIDTH"] == 16
    )
    assert m["USE_EXPLICIT_FMA"] is True and m["USE_SINKS"] is False


def test_balanced_launch_strides_and_addressing_flags(stack, monkeypatch):
    _ran, main, _reduce, (q, k, out) = balanced_call(stack, monkeypatch)
    m = main.launches[0][2]
    for dim in range(4):
        assert m[f"stride_k_cache_{dim}"] == k.stride(dim)
        assert m[f"stride_v_cache_{dim}"] == k.stride(dim)
    assert (m["query_stride_0"], m["query_stride_1"]) == (q.stride(0), q.stride(1))
    assert (m["output_stride_0"], m["output_stride_1"]) == (
        out.stride(0),
        out.stride(1),
    )
    assert m["block_table_stride"] == 2 and m["num_seqs"] == 3 and m["num_blocks"] == 2
    assert m["USE_LOAD_BUFFER_OP"] is True and m["USE_STORE_BUFFER_OP"] is True
    # a cache or output past 2 GiB addresses with plain pointers
    _, main_big, _, _ = balanced_call(stack, monkeypatch, blocks=2**31)
    assert main_big.launches[0][2]["USE_LOAD_BUFFER_OP"] is False
    assert main_big.launches[0][2]["USE_STORE_BUFFER_OP"] is True


def test_balanced_launch_drops_to_one_buffer_when_the_tiles_do_not_fit_the_lds(
    stack, monkeypatch
):
    # the budget is checked against 4 * TILE_SIZE * HEAD_SIZE * 1 byte = 16 KiB
    _, main, _, _ = balanced_call(stack, monkeypatch, lds=16_384)
    assert main.launches[0][2]["NUM_BUFFERS"] == 2  # exactly the budget still fits
    _, main, _, _ = balanced_call(stack, monkeypatch, lds=16_383)
    assert main.launches[0][2]["NUM_BUFFERS"] == 1
    _, main, reduce, _ = balanced_call(stack, monkeypatch, tile=128, lds=16_384)
    assert (
        main.launches[0][2]["NUM_BUFFERS"] == 1
        and main.launches[0][2]["TILE_SIZE"] == 128
    )
    # the reduce replays the plan with the tile the plan was made with (128 keys), not
    # with the cache's page size (64)
    assert reduce.launches[0][2]["TILE"] == 128


def test_balanced_launch_declines_what_it_does_not_serve(stack, monkeypatch):
    ran, main, reduce, _ = balanced_call(stack, monkeypatch, supported=False)
    assert ran is False and main.launches == [] and reduce.launches == []
    ran, main, reduce, _ = balanced_call(stack, monkeypatch, window=(2047, 0))
    assert ran is False and main.launches == [] and reduce.launches == []
    # a launcher config whose query block is wider than the 8 verify queries (a
    # 256-row block over 8 query heads a KV head holds 32 positions)
    ran, main, reduce, _ = balanced_call(stack, monkeypatch, block_m=256)
    assert ran is False and main.launches == [] and reduce.launches == []
    ran, main, _, _ = balanced_call(stack, monkeypatch, block_m=64)
    assert ran is True and main.launches[0][2]["BLOCK_M"] == 64


def test_balanced_launch_override_pins_one_target_for_every_batch_width(
    stack, monkeypatch
):
    balanced, gluon = stack["balanced_attn"], stack["gluon"]
    main, reduce = Recorder(), Recorder()
    monkeypatch.setattr(gluon, "_unified_attention_gluon_kernel", main)
    monkeypatch.setattr(balanced, "_d1_reduce_kernel", reduce)
    monkeypatch.setattr(balanced, "triton", emu.triton)
    driver_module(monkeypatch)
    q = torch.zeros(16, 32, 64, dtype=torch.float8_e4m3fn)
    k = torch.zeros(2, 4, 4, 64, 16, dtype=torch.float8_e4m3fn)
    out = torch.zeros(16, 32, 64, dtype=torch.bfloat16)
    args = (
        q,
        k,
        k,
        out,
        torch.tensor([0, 8, 16], dtype=torch.int32),
        torch.tensor([100, 100], dtype=torch.int32),
        8,
        100,
        0.125,
        (-1, -1),
        torch.zeros(2, 2, dtype=torch.int32),
        None,
        None,
        None,
    )
    assert balanced.balanced_verify_attention(
        *args, target_programs=640, min_tiles=4, gate=out, gate_norm_eps=1e-5
    )
    m, r = main.launches[0][2], reduce.launches[0][2]
    assert (
        m["BAL_TARGET"],
        m["BAL_TARGET_MID"],
        m["BAL_TARGET_ONE"],
        m["BAL_MIN_TILES"],
    ) == (
        640,
        640,
        640,
        4,
    )
    assert main.launches[0][0] == (4, 640 // 4 + 2)
    assert (r["TARGET"], r["TARGET_MID"], r["TARGET_ONE"], r["MIN_TILES"]) == (
        640,
        640,
        640,
        4,
    )
    assert r["GATE_EPS"] == 1e-5


# ---- the FP8 projection ---------------------------------------------------------------------


@pytest.fixture
def projection(stack, fixed, monkeypatch):
    """`muse_qkvg_project` with a recorded forward context, and the two GEMMs it picks
    between recorded."""
    qkvg = stack["qkvg"]
    state = SimpleNamespace(prefill=False, fp8_calls=[], bf16_calls=[])
    monkeypatch.setattr(
        qkvg,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(is_prefill=state.prefill)),
    )

    def gemm(codes, weight, x_scale, w_scale):
        state.fp8_calls.append((codes, weight, x_scale, w_scale))
        x = e4m3_decode(codes.view(torch.uint8)) * x_scale.double().reshape(-1, 1)
        w = e4m3_decode(weight.view(torch.uint8)) * w_scale.double().reshape(-1, 1)
        return (x @ w.T).to(torch.bfloat16)

    def mm(x, weight, otype=None):
        state.bf16_calls.append((x, weight, otype))
        return (x.double() @ weight.double().T).to(otype)

    monkeypatch.setattr(qkvg, "muse_qkvg_gemm", gemm)
    monkeypatch.setattr(qkvg, "tgemm", SimpleNamespace(mm=mm))
    return qkvg, state


def projection_inputs(rows, n=96, k=64):
    generator = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, k, generator=generator).to(torch.bfloat16)
    weight = (torch.randn(n, k, generator=generator) * 0.1).to(torch.bfloat16)
    scale = weight.float().abs().amax(dim=1, keepdim=True) / 448.0
    weight_fp8 = e4m3_round(weight.float() / scale).view(torch.float8_e4m3fn)
    return x, weight, weight_fp8, scale


@pytest.mark.parametrize(
    "rows,prefill,fp8",
    [
        (1, False, False),
        (32, False, False),
        (33, False, True),
        (64, False, True),
        (128, False, True),
        (136, False, True),
        (256, False, True),
        (512, False, True),
        (513, False, False),
        (64, True, False),
        (40, True, False),
    ],
)
def test_projection_runs_fp8_only_for_decode_batches_of_33_to_512_rows(
    projection, rows, prefill, fp8
):
    qkvg, state = projection
    state.prefill = prefill
    x, weight, weight_fp8, scale = projection_inputs(rows)
    out = qkvg.muse_qkvg_project(x, weight, weight_fp8, scale)
    assert out.shape == (rows, 96) and out.dtype == torch.bfloat16
    assert (len(state.fp8_calls), len(state.bf16_calls)) == ((1, 0) if fp8 else (0, 1))
    exact = (x.double() @ weight.double().T).to(torch.bfloat16)
    if fp8:
        # E4M3 activations and weights: close to the bf16 product, not equal to it
        error = (out.double() - exact.double()).norm() / exact.double().norm()
        assert 0 < error < 0.08
    else:
        assert torch.equal(out, exact)
        assert state.bf16_calls[0][2] == torch.bfloat16


def test_projection_hands_the_gemm_per_row_codes_and_scales(projection):
    qkvg, state = projection
    x, weight, weight_fp8, scale = projection_inputs(48)
    qkvg.muse_qkvg_project(x, weight, weight_fp8, scale)
    codes, w, x_scale, w_scale = state.fp8_calls[0]
    row_amax = x.float().abs().amax(dim=1)
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == x.shape
    torch.testing.assert_close(x_scale.reshape(-1), row_amax / 448.0, rtol=1e-6, atol=0)
    # codes x scale give x back to within the E4M3 spacing (one E4M3 step of a value, and
    # the subnormal step of the row's own scale)
    back = e4m3_decode(codes.view(torch.uint8)) * x_scale.double().reshape(-1, 1)
    bound = 0.0625 * x.double().abs() + row_amax.double().reshape(-1, 1) * 0.002
    assert bool(((back - x.double()).abs() <= bound).all())
    assert w is weight_fp8 and w_scale is scale


@pytest.mark.parametrize(
    "rows,prefill,want_fp8", [(40, False, True), (8, False, False), (64, True, False)]
)
def test_encoded_projection_slices_buffers_inside_window_and_uses_bf16_outside(
    projection, monkeypatch, rows, prefill, want_fp8
):
    qkvg, state = projection
    state.prefill = prefill
    x, weight, weight_fp8, weight_scale = projection_inputs(rows)
    codes_buf = torch.zeros((512, 64), dtype=torch.float8_e4m3fn)
    scales_buf = torch.ones((512, 1), dtype=torch.float32)

    def no_reencode(inp):
        raise AssertionError("the encoded consumer must not re-encode x")

    monkeypatch.setattr(qkvg, "encode_rows", no_reencode)
    out = qkvg.muse_qkvg_project_encoded(
        x, weight, weight_fp8, weight_scale, codes_buf, scales_buf
    )
    assert out.shape == (rows, 96) and out.dtype == torch.bfloat16
    if want_fp8:
        ((got_codes, got_weight, got_scales, got_w_scale),) = state.fp8_calls
        assert got_codes.shape == (rows, 64) and got_scales.shape == (rows, 1)
        assert got_codes.data_ptr() == codes_buf.data_ptr()
        assert got_weight is weight_fp8 and got_w_scale is weight_scale
        assert state.bf16_calls == []
    else:
        assert state.fp8_calls == [] and len(state.bf16_calls) == 1


def test_encoded_projection_fake_shape(stack):
    x = torch.zeros((40, 64), dtype=torch.bfloat16)
    weight = torch.zeros((96, 64), dtype=torch.bfloat16)
    codes = torch.zeros((512, 64), dtype=torch.float8_e4m3fn)
    scales = torch.ones((512, 1), dtype=torch.float32)
    weight_fp8 = torch.zeros((96, 64), dtype=torch.float8_e4m3fn)
    out = stack["qkvg"]._muse_qkvg_project_encoded_fake(
        x, weight, weight_fp8, torch.ones(96, 1), codes, scales
    )
    assert out.shape == (40, 96) and out.dtype == torch.bfloat16


def test_qkvg_project_fake_has_the_shape_and_dtype_of_the_real_op(stack):
    x = torch.zeros(7, 64, dtype=torch.bfloat16)
    out = stack["qkvg"]._muse_qkvg_project_fake(
        x,
        torch.zeros(96, 64, dtype=torch.bfloat16),
        torch.zeros(96, 64, dtype=torch.float8_e4m3fn),
        torch.zeros(96, 1),
    )
    assert out.shape == (7, 96) and out.dtype == torch.bfloat16
    assert out.device == x.device


def test_qkvg_gemm_wrapper_flattens_the_scales_for_the_triton_gemm(fixed, monkeypatch):
    calls = []
    module = types.ModuleType("aiter.ops.triton.gemm.basic.gemm_a8w8")
    module.gemm_a8w8 = lambda *args, **kwargs: calls.append((args, kwargs)) or "out"
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.gemm.basic.gemm_a8w8", module)
    codes = torch.zeros(40, 64, dtype=torch.float8_e4m3fn)
    weight = torch.zeros(96, 64, dtype=torch.float8_e4m3fn)
    x_scale, w_scale = torch.ones(40, 1), torch.ones(96, 1)
    assert fixed.muse_qkvg_gemm(codes, weight, x_scale, w_scale) == "out"
    ((args, kwargs),) = calls
    assert args[0] is codes and args[1] is weight
    assert args[2].shape == (40,) and args[3].shape == (96,)
    assert kwargs == {"bias": None, "dtype": torch.bfloat16}


# ---- the driver patch the layer's constructor installs -----------------------------------


def tail_mask_driver(monkeypatch, *, without=()):
    """A stand-in ``aiter.ops.triton.unified_attention`` whose function's globals hold the
    symbols the patch rebinds; returns (those globals, the stock objects in them)."""
    module = types.ModuleType("aiter.ops.triton.unified_attention")
    module.unified_attention = types.FunctionType(
        (lambda: None).__code__, module.__dict__, "unified_attention"
    )
    stock = {
        "_unified_attention_kernel_gfx950": "stock gluon kernel",
        "kernel_unified_attention": "stock triton kernel",
        "get_unified_attention_config": lambda name, p, backend="triton", arch=None: {},
    }
    for name in without:
        del stock[name]
    module.__dict__.update(stock)
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.unified_attention", module)
    parent = sys.modules.get("aiter.ops.triton")
    if parent is not None:
        monkeypatch.setattr(parent, "unified_attention", module, raising=False)
    return module.__dict__, stock


def test_tail_mask_install_rebinds_the_driver_kernels_and_stacks_the_config_hooks(
    stack, monkeypatch
):
    fixed = stack["fixed_fp8"]
    monkeypatch.setattr(fixed, "_tail_mask_installed", False)
    namespace, stock = tail_mask_driver(monkeypatch)
    fixed.install_gfx950_fp8_tail_mask()
    assert (
        namespace["_unified_attention_kernel_gfx950"]
        is stack["gluon"]._unified_attention_gluon_kernel
    )
    assert (
        namespace["kernel_unified_attention"]
        is stack["triton"].kernel_unified_attention
    )
    # the config hooks wrap the driver's in this order: the long-context verify split
    # first, then the reduce launcher, then the draft split outermost
    draft = namespace["get_unified_attention_config"]
    reduce = draft._inner
    long_context = reduce._inner
    assert draft._muse_draft_split is True and reduce._muse_reduce_tune is True
    assert long_context._muse_long_ctx_split is True
    assert long_context._original is stock["get_unified_attention_config"]
    assert fixed._tail_mask_installed is True
    # the patch is process-wide and made once: the next layer finds it done
    namespace["kernel_unified_attention"] = "rebound by someone else"
    fixed.install_gfx950_fp8_tail_mask()
    assert namespace["get_unified_attention_config"] is draft
    assert namespace["kernel_unified_attention"] == "rebound by someone else"


@pytest.mark.parametrize(
    "missing", ["_unified_attention_kernel_gfx950", "kernel_unified_attention"]
)
def test_tail_mask_install_refuses_a_driver_without_the_kernels_it_rebinds(
    stack, monkeypatch, missing
):
    fixed = stack["fixed_fp8"]
    monkeypatch.setattr(fixed, "_tail_mask_installed", False)
    namespace, stock = tail_mask_driver(monkeypatch, without=(missing,))
    with pytest.raises(ValueError, match=missing):
        fixed.install_gfx950_fp8_tail_mask()
    assert fixed._tail_mask_installed is False
    # refused before anything was touched
    for name, value in stock.items():
        assert namespace[name] is value
    assert missing not in namespace


@pytest.mark.parametrize(
    "module,installer",
    [
        ("attn_reduce_tune", "install_muse_reduce_tune"),
        ("attn_split_tune", "install_muse_draft_split"),
        ("fixed_fp8", "_install_long_context_verify_split"),
    ],
)
def test_installing_a_config_hook_twice_wraps_the_driver_once(stack, module, installer):
    def stock(name, params, backend="triton", arch=None):
        return {}

    bindings = {"get_unified_attention_config": stock}
    install = getattr(stack[module], installer)
    install(bindings)
    wrapped = bindings["get_unified_attention_config"]
    assert wrapped is not stock
    install(bindings)
    assert bindings["get_unified_attention_config"] is wrapped


# ---- MuseFixedFp8Attention: construction and forward ---------------------------------------


@pytest.fixture
def construct(stack, monkeypatch):
    """``MuseFixedFp8Attention(**kwargs)`` with AITER's base constructor replaced by one
    that sets the three attributes the layer reads from it, and the driver patch (tested
    above) recorded rather than run; returns (build, installs)."""
    fixed = stack["fixed_fp8"]
    installs = []
    monkeypatch.setattr(
        fixed, "install_gfx950_fp8_tail_mask", lambda: installs.append(True)
    )

    def base_init(
        self, *, kv_cache_dtype="fp8", kv_scale_float=1.0, sliding_window=0, **kwargs
    ):
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_scale_float = kv_scale_float
        self.sliding_window = sliding_window

    monkeypatch.setattr(fixed.PagedAttentionImpl, "__init__", base_init)
    return fixed.MuseFixedFp8Attention, installs


def test_constructor_requires_the_unit_scale_fp8_cache_before_it_patches_the_driver(
    construct,
):
    build, installs = construct
    for dtype in ("bf16", "auto", "fp8_e5m2"):
        with pytest.raises(ValueError, match="unit-scale E4M3"):
            build(kv_cache_dtype=dtype)
    with pytest.raises(ValueError, match="unit-scale E4M3"):
        build(kv_scale_float=0.5)
    assert installs == []
    layer = build()
    assert installs == [True]
    assert layer.fused_prologue is False and layer.muse_q_scale is None
    assert layer._gate is None and layer._gate_done is False
    assert layer.per_token_quant is False and layer.swa_hybrid is False


def test_constructor_runs_the_fused_prologue_whenever_a_q_scale_is_given(construct):
    build, _ = construct
    for scale in (0.125, 0.0):
        layer = build(muse_q_scale=scale, muse_norm_eps=1e-6)
        assert layer.fused_prologue is True
        assert (layer.muse_q_scale, layer.muse_norm_eps) == (scale, 1e-6)
    assert build(muse_norm_eps=1e-6).fused_prologue is False


def test_constructor_picks_the_swa_pool_layout_only_for_a_sliding_window_layer(
    construct, stack, monkeypatch
):
    build, _ = construct
    fixed = stack["fixed_fp8"]
    config, asked = object(), []
    swa_window = importlib.import_module("atom.model_engine.swa_window")
    monkeypatch.setattr(
        importlib.import_module("atom.config"),
        "get_current_atom_config",
        lambda: config,
    )
    monkeypatch.setattr(
        swa_window, "swa_hybrid_enabled", lambda c: asked.append(c) or True
    )
    full = build(sliding_window=0)
    assert full.swa_hybrid is False and asked == []  # a full-attention layer never asks
    assert type(full.kv_layout) is fixed.MuseUnitScaleLayout
    windowed = build(sliding_window=2048)
    assert windowed.swa_hybrid is True and asked == [config]
    assert type(windowed.kv_layout) is fixed.MuseSwaUnitScaleLayout
    monkeypatch.setattr(swa_window, "swa_hybrid_enabled", lambda c: False)
    assert build(sliding_window=2048).swa_hybrid is False

    def no_config(c):
        raise RuntimeError("no current ATOM config")

    monkeypatch.setattr(swa_window, "swa_hybrid_enabled", no_config)
    fallen_back = build(sliding_window=2048)  # single-pool layout, as in unit tests
    assert fallen_back.swa_hybrid is False
    assert type(fallen_back.kv_layout) is fixed.MuseUnitScaleLayout


@pytest.fixture
def forward_log(stack, monkeypatch):
    """The base ``forward`` and ``torch.ops.muse_k1.attn_out_gate`` as recorders."""
    fixed = stack["fixed_fp8"]
    log = SimpleNamespace(
        calls=[], state=[], gate_ops=[], applies_gate=False, raises=None, out=object()
    )

    def base_forward(self, *args, **kwargs):
        log.calls.append((args, kwargs))
        log.state.append((self._gate, self._gate_done))
        if log.applies_gate:  # the reduce of the split attention applied it
            self._gate_done = True
        if log.raises is not None:
            raise log.raises
        return log.out

    def attn_out_gate(o, gate, eps):
        log.gate_ops.append((o, gate, eps))
        return "gated by the op"

    monkeypatch.setattr(fixed.PagedAttentionImpl, "forward", base_forward)
    monkeypatch.setattr(
        torch.ops,
        "muse_k1",
        SimpleNamespace(attn_out_gate=attn_out_gate),
        raising=False,
    )
    return log


def call_forward(layer, *, q_scale, qkv):
    return layer.forward(
        "q", "k", "v", "cache", "meta", "pos", q_scale, qkv, "out", extra=1
    )


def test_forward_with_a_gate_applies_it_with_the_fallback_op_unless_the_read_did(
    stack, forward_log
):
    fixed = stack["fixed_fp8"]
    layer = attention(fixed, fused=True)
    gate, qkv = torch.randn(4, 64), torch.zeros(1)
    out = call_forward(layer, q_scale=gate, qkv=qkv)
    # the base forward gets no q_scale (it carries the gate in the layer's state) and
    # the rest as given
    ((args, kwargs),) = forward_log.calls
    assert args == ("q", "k", "v", "cache", "meta", "pos", None, qkv, "out")
    assert kwargs == {"extra": 1}
    assert forward_log.state == [(gate, False)]
    assert out == "gated by the op"
    assert forward_log.gate_ops == [(forward_log.out, gate, 1e-6)]
    assert layer._gate is None and layer._gate_done is False  # nothing stays set
    # the read applied the gate in its reduce: the result is the base forward's
    forward_log.applies_gate = True
    forward_log.gate_ops.clear()
    assert call_forward(layer, q_scale=gate, qkv=qkv) is forward_log.out
    assert forward_log.gate_ops == []
    assert layer._gate is None and layer._gate_done is False


@pytest.mark.parametrize(
    "fused,has_qkv,has_scale",
    [(False, True, True), (True, False, True), (True, True, False)],
    ids=["unfused_layer", "no_qkv", "no_gate"],
)
def test_forward_without_all_of_gate_qkv_and_fused_layer_passes_q_scale_through(
    stack, forward_log, fused, has_qkv, has_scale
):
    layer = attention(stack["fixed_fp8"], fused=fused)
    scale = torch.randn(3) if has_scale else None
    qkv = torch.zeros(1) if has_qkv else None
    out = call_forward(layer, q_scale=scale, qkv=qkv)
    ((args, _),) = forward_log.calls
    assert args[6] is scale and args[7] is qkv
    assert forward_log.state == [(None, False)]
    assert out is forward_log.out and forward_log.gate_ops == []


def test_forward_clears_its_gate_state_when_the_read_raises(stack, forward_log):
    layer = attention(stack["fixed_fp8"], fused=True)
    forward_log.raises = RuntimeError("kernel failed")
    with pytest.raises(RuntimeError, match="kernel failed"):
        call_forward(layer, q_scale=torch.randn(2), qkv=torch.zeros(1))
    assert layer._gate is None and layer._gate_done is False
    assert forward_log.gate_ops == []


def test_dispatch_backend_is_the_fp8_page_read(stack):
    layer = attention(stack["fixed_fp8"])
    assert layer.dispatch_backend(None, None, None, None) == layer._read_fp8_pages


# ---- rope_cache with the fused prologue the Triton kernel does not serve --------------------


@pytest.fixture
def prologue_op(monkeypatch):
    """``torch.ops.muse_k1.attn_prologue`` as a recorder that splits the projection
    ``[rows, (32 + 4 + 4) * 64]`` into q / k / v rows."""
    calls = []

    def attn_prologue(qkv, position, cos, sin, scale, eps):
        calls.append((qkv, position, cos, sin, scale, eps))
        return (
            qkv[:, : Q_HEADS * DIM].contiguous(),
            qkv[:, Q_HEADS * DIM : (Q_HEADS + KV_HEADS) * DIM].contiguous(),
            qkv[:, (Q_HEADS + KV_HEADS) * DIM :].contiguous(),
        )

    monkeypatch.setattr(
        torch.ops,
        "muse_k1",
        SimpleNamespace(attn_prologue=attn_prologue),
        raising=False,
    )
    return calls


def projection_rows(rows, seed, *, strided=False):
    generator = torch.Generator().manual_seed(seed)
    width = (Q_HEADS + 2 * KV_HEADS) * DIM
    if strided:  # the last dimension is not contiguous: the Triton kernel declines it
        return (torch.randn(width, rows, generator=generator) * 2).to(torch.bfloat16).T
    return (torch.randn(rows, width, generator=generator) * 2).to(torch.bfloat16)


@pytest.mark.parametrize(
    "prefill,strided,cos_dtype",
    [
        (
            False,
            True,
            torch.bfloat16,
        ),  # a verify batch, an awkwardly strided projection
        (False, False, torch.float32),  # a verify batch, float32 rotary caches
        (True, False, torch.bfloat16),  # a prefill batch
    ],
    ids=["strided_qkv", "fp32_rotary", "prefill"],
)
def test_fused_prologue_falls_back_to_the_op_and_writes_what_it_returns(
    stack, fixed, prologue_op, prefill, strided, cos_dtype
):
    rows = 8
    cos = torch.randn(64, 1, 32).to(cos_dtype)
    sin = torch.randn(64, 1, 32).to(cos_dtype)
    rotary = SimpleNamespace(cos_cache=cos, sin_cache=sin)
    qkv = projection_rows(rows, seed=21, strided=strided)
    q_in, k_in, v_in = qkv_inputs(
        rows, seed=22
    )  # the raw views: only their shapes count
    position = torch.arange(rows)
    slots = (torch.arange(rows, dtype=torch.int64) * 3 + 1) % (POOL_BLOCKS * PAGE)
    caches = empty_kv_caches(POOL_BLOCKS, KV_HEADS, DIM, PAGE)
    ctx = forward_context(caches[:2], prefill=prefill, slots=slots)
    layer = attention(fixed, fused=True, rotary_emb=rotary)
    q_out, k_out, v_out, k_cache, v_cache, scale_k, scale_v = layer.rope_cache(
        q_in, k_in, v_in, qkv, position, ctx
    )
    ((c_qkv, c_pos, c_cos, c_sin, c_scale, c_eps),) = prologue_op
    assert c_qkv is qkv and c_pos is position and (c_scale, c_eps) == (0.125, 1e-6)
    assert c_cos.shape == (64, 32) and torch.equal(c_cos, cos.view(64, 32))
    assert c_sin.shape == (64, 32) and torch.equal(c_sin, sin.view(64, 32))
    # what the op returned, reshaped to heads, is what lands in the cache
    q_want = qkv[:, : Q_HEADS * DIM].reshape(rows, Q_HEADS, DIM)
    k_want = qkv[:, Q_HEADS * DIM : (Q_HEADS + KV_HEADS) * DIM].reshape(
        rows, KV_HEADS, DIM
    )
    v_want = qkv[:, (Q_HEADS + KV_HEADS) * DIM :].reshape(rows, KV_HEADS, DIM)
    assert torch.equal(k_out, k_want) and torch.equal(v_out, v_want)
    if prefill:
        assert torch.equal(q_out, q_want)  # a prefill reads bf16 q
    else:
        assert torch.equal(q_out.view(torch.uint8), e4m3_round(q_want.float()))
    want_k, want_v = expected_kv_cache(
        e4m3_round(k_want.float()),
        e4m3_round(v_want.float()),
        slots,
        caches[2],
        caches[3],
    )
    assert torch.equal(k_cache.view(torch.uint8), want_k)
    assert torch.equal(v_cache.view(torch.uint8), want_v)
    assert scale_k is scale_v is layer._pa_decode_bf16_asm_scale


def test_fused_prologue_without_rotary_caches_hands_the_op_no_cos_or_sin(
    stack, fixed, prologue_op
):
    rows = 8
    qkv = projection_rows(rows, seed=23, strided=True)
    q_in, k_in, v_in = qkv_inputs(rows, seed=24)
    caches = empty_kv_caches(POOL_BLOCKS, KV_HEADS, DIM, PAGE)
    ctx = forward_context(caches[:2], prefill=False, slots=torch.arange(rows))
    attention(fixed, fused=True).rope_cache(q_in, k_in, v_in, qkv, None, ctx)
    ((_, _, c_cos, c_sin, _, _),) = prologue_op
    assert c_cos is None and c_sin is None
