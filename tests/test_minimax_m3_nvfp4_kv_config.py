# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 NVFP4 sparse KV: the startup refusal and the pool layout.

Both run without a GPU. The refusal keeps a deployment the kernels cannot serve
from starting (it would otherwise fail inside a Gluon compile, or on gfx942 inside
an inline-asm build); the pool test pins the byte layout the kernels address.
"""

import pytest
import torch

from atom.config import (
    m3_nvfp4_stage_unsupported_reason,
    m3_reuses_index_topk,
    m3_sparse_kv_nvfp4_unsupported_reason,
)
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.pool_rows import KvGeometry

# MiniMax-M3.1: 64 q heads, 4 kv heads.
HEADS, KV_HEADS = 64, 4


@pytest.mark.parametrize(
    "gfx, tp, reuses_topk, refused",
    [
        ("gfx950", 4, False, None),  # TP4: 16 q heads per kv head
        ("gfx950", 2, False, None),  # TP2: 32 / 2 = 16
        ("gfx1250", 4, False, None),
        ("gfx942", 4, False, "needs gfx950 or gfx1250"),
        ("gfx950", 8, False, "got 8 at TP8"),  # kv heads replicate
        ("gfx950", 4, True, "top-k-reusing"),
    ],
)
def test_refusal(gfx, tp, reuses_topk, refused):
    reason = m3_sparse_kv_nvfp4_unsupported_reason(
        gfx, tp, HEADS, KV_HEADS, reuses_topk
    )
    if refused is None:
        assert reason is None
    else:
        assert refused in reason


def test_plugin_mode_refuses_the_nvfp4_pool():
    # The vLLM / SGLang bridges bind their own caches: refused, not silently FP8.
    reason = m3_sparse_kv_nvfp4_unsupported_reason(
        "gfx950", 4, HEADS, KV_HEADS, False, plugin=True
    )
    assert "plugin mode" in reason


# Four sparse layers out of six (layers 1 and 3 dense).
SPARSE = {"sparse_attention_config": {"sparse_attention_freq": [1, 0, 1, 0, 1, 1]}}


@pytest.mark.parametrize(
    "fields, reuses",
    [
        ({}, False),
        ({"use_index_cache": False, "index_topk_pattern": ["F", "S"]}, False),
        ({"use_index_cache": True}, False),
        ({"use_index_cache": True, "index_topk_freq": 4}, True),
        # An explicit pattern takes precedence over the frequency, both ways.
        (
            {
                "use_index_cache": True,
                "index_topk_freq": 1,
                "index_topk_pattern": ["F", "S"],
            },
            True,
        ),
        (
            {
                "use_index_cache": True,
                "index_topk_freq": 4,
                "index_topk_pattern": ["F", "F"],
            },
            False,
        ),
        # The offset shifts sharing past every sparse layer: none reuses.
        (
            {
                "use_index_cache": True,
                "index_topk_freq": 4,
                "index_skip_topk_offset": 1000,
            },
            False,
        ),
        # An "S" past the last sparse layer's ordinal (3) is never read.
        (
            {"use_index_cache": True, "index_topk_pattern": ["F", "F", "F", "F", "S"]},
            False,
        ),
        ({"use_index_cache": True, "index_topk_pattern": ["F", "F", "F", "S"]}, True),
    ],
)
def test_reuses_index_topk_follows_the_model_rule(fields, reuses):
    """The startup check's rule is the model's schedule over its sparse layers."""
    from types import SimpleNamespace

    from atom.models.minimax_m3.index_schedule import should_skip_index_topk

    cfg = SimpleNamespace(**SPARSE, **fields)
    assert m3_reuses_index_topk(cfg) is reuses
    assert reuses is any(should_skip_index_topk(cfg, layer)[0] for layer in range(6))


@pytest.mark.parametrize(
    "stage_pages, index_pages, refused",
    [
        (2, 1, True),  # a 256-row capture bucket over a one-page pool
        (128, 127, True),
        (128, 128, False),
        (128, 57011, False),  # M3.1 TP4 at --gpu-memory-utilization 0.9
    ],
)
def test_nvfp4_staging_must_fit_a_persistent_index_pool(
    stage_pages, index_pages, refused
):
    """AITER's page-128 writer checks the index cache against the KV staging
    pages it is given, and graph capture runs buckets larger than the pool, so
    a pool smaller than the staging buffer is refused at bind time."""
    reason = m3_nvfp4_stage_unsupported_reason(stage_pages, index_pages)
    assert (reason is not None) is refused
    if refused:
        assert "one full step" in reason


def test_nvfp4_pool_fields_and_views():
    layers, block, heads, dim = 60, 128, 1, 128
    pool = MhaKvPool(
        layers=layers,
        block_size=block,
        num_kv_heads=heads,
        head_dim=dim,
        kv_dtype=torch.float8_e4m3fn,
        kv_format="nvfp4",
    )
    # Per (token, head): D/2 payload bytes and D/16 E4M3 scales, for K and V.
    per_layer = 2 * heads * block * (dim // 2 + dim // 16)
    assert pool.entry_bytes == layers * per_layer
    fp8 = MhaKvPool(
        layers=layers,
        block_size=block,
        num_kv_heads=heads,
        head_dim=dim,
        kv_dtype=torch.float8_e4m3fn,
    )
    assert pool.entry_bytes < 0.6 * fp8.entry_bytes

    pool.allocate(3, "cpu")
    k, v = pool.kv_views(5)
    ks, vs = pool.scale_views(5)
    assert k.shape == v.shape == (3, heads, block, dim // 2) and k.dtype == torch.uint8
    assert ks.shape == vs.shape == (3, heads, block, dim // 16)
    assert ks.dtype == torch.uint8
    # Layers do not alias: a write to one layer's K leaves its neighbour alone.
    k.fill_(7)
    assert int(pool.kv_views(4)[0].sum()) == 0 and int(pool.kv_views(6)[0].sum()) == 0


def test_geometry_name():
    # The default name is what KV-transfer region roles were keyed on before.
    assert str(KvGeometry(1, 128)) == "h1d128"
    assert str(KvGeometry(1, 128, kv_format="nvfp4")) == "h1d128nvfp4"


@pytest.mark.parametrize("heads", [1, 4])
def test_nvfp4_pool_units_name_their_format_and_cut_by_head(heads):
    """PD PAGE units of the pool: K/V and their scales are head-major per
    128-token page (the page the sparse layers read them in), so each unit is
    one run of this rank's heads, and each names its format: an e2m1 payload of
    head_dim and E4M3 scales of head_dim / 16."""
    block, dim = 128, 128
    pool = MhaKvPool(
        layers=2,
        block_size=block,
        num_kv_heads=heads,
        head_dim=dim,
        kv_dtype=torch.float8_e4m3fn,
        kv_format="nvfp4",
    )
    pool.allocate(3, "cpu")
    pages = pool.transfer_pages("mha", "mha.x", [10, 11], [block, block])
    formats = {(p.unit_spec.field, p.unit_spec.dim, p.unit_spec.dtype) for p in pages}
    assert formats == {
        ("k", dim, "nvfp4"),
        ("v", dim, "nvfp4"),
        ("k_scale", dim // 16, "e4m3"),
        ("v_scale", dim // 16, "e4m3"),
    }
    assert {p.unit_spec.layer for p in pages} == {10, 11}
    for page in pages:
        assert page.head_major_runs[0] == heads
