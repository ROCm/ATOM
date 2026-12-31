# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3's NVFP4 K/V pool (``ATOM_M3_SPARSE_KV_NVFP4``) without a GPU: what startup
refuses, and the byte layout the kernels address."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

import atom.config as config_module
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.pool_rows import KvGeometry
from atom.model_ops.minimax_m3.mxfp4_pages import Mxfp4KvLayout
from atom.model_ops.minimax_m3.nvfp4_pages import TOKEN_NVFP4, Nvfp4KvLayout
from atom.models.minimax_m3.config import validate_runtime_config
from atom.models.minimax_m3.index_schedule import (
    reuses_index_topk,
    should_skip_index_topk,
)


@pytest.fixture
def check(monkeypatch):
    """`validate_runtime_config` with the pool on, on M3.1's heads (64 query, 4 KV)."""
    monkeypatch.setenv("ATOM_M3_SPARSE_KV_NVFP4", "1")

    def run(*, arch="gfx1250", plugin_mode=False, text=(), **fields):
        chip = types.ModuleType("aiter.jit.utils.chip_info")  # the CPU job has no aiter
        chip.get_gfx_runtime = lambda: arch
        monkeypatch.setitem(sys.modules, "aiter.jit.utils.chip_info", chip)
        monkeypatch.setattr(config_module, "is_plugin_mode", lambda: plugin_mode)
        hf_config = SimpleNamespace(
            num_attention_heads=64,
            num_key_value_heads=4,
            sparse_attention_config={"sparse_attention_freq": [1, 1, 1, 1]},
            **dict(text),
        )
        config = {
            "kv_cache_dtype": "fp8",
            "index_cache_dtype": "fp8",
            "kv_cache_block_size": 128,
            "kv_transfer_config": {},
            "speculative_config": None,
            "tensor_parallel_size": 1,
            "enable_dp_attention": False,
            "sequence_parallel_size": 1,
            "hf_config": hf_config,
        }
        validate_runtime_config(SimpleNamespace(**{**config, **fields}))

    return run


MORIIO = {"kv_connector": "moriio", "kv_role": "kv_producer"}
FABRIC = {**MORIIO, "moriio_backend": "fabric"}
STORE = {"kv_connector": "mooncake_store"}


def _multi(*subs):
    return {"kv_connector": "multi", "connectors": list(subs)}


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"tensor_parallel_size": 4},
        # Every rank of a DP attention group runs TP 1, whatever -tp says.
        {"tensor_parallel_size": 8, "enable_dp_attention": True},
        {"sequence_parallel_size": 4},
        {"index_cache_dtype": "bf16"},
        {"kv_transfer_config": FABRIC},
        {"kv_transfer_config": _multi(FABRIC)},
    ],
)
def test_the_pool_is_admitted(check, fields):
    check(**fields)


@pytest.mark.parametrize(
    "fields, why",
    [
        ({"tensor_parallel_size": 8}, "got 8 and 1 .* over 8 ranks"),
        ({"sequence_parallel_size": 8}, "got 8 and 1 .* over 8 ranks"),
        (
            {
                "tensor_parallel_size": 4,
                "enable_dp_attention": True,
                "sequence_parallel_size": 8,
            },
            "got 8 and 1 .* over 8 ranks",
        ),
        ({"arch": "gfx950"}, "needs gfx1250, got gfx950"),
        ({"plugin_mode": True}, "vLLM/SGLang bridges"),
        ({"kv_cache_dtype": "nvfp4"}, "needs --kv-cache-dtype fp8, got nvfp4"),
        ({"kv_cache_dtype": "bf16"}, "needs --kv-cache-dtype fp8, got bf16"),
        ({"index_cache_dtype": "nvfp4"}, "got --index-cache-dtype nvfp4"),
        ({"text": {"use_index_cache": True, "index_topk_freq": 4}}, "top-k"),
        # 256 is what the fp8 cache takes beside 128; 16 is the flag's default.
        ({"kv_cache_block_size": 256}, "needs --block-size 128, got 256"),
        ({"kv_cache_block_size": 16}, "needs --block-size 128, got 16"),
    ],
)
def test_startup_refuses_what_the_pool_does_not_cover(check, fields, why):
    with pytest.raises(ValueError, match=f"ATOM_M3_SPARSE_KV_NVFP4: .*{why}"):
        check(**fields)


@pytest.mark.parametrize(
    "transfer, others",
    [
        (MORIIO, "moriio"),  # RDMA
        ({"kv_connector": "mooncake"}, "mooncake"),
        ({"kv_connector": "lmcache_offload"}, "lmcache_offload"),
        (STORE, "mooncake_store"),
        ({"kv_connector": "umbp_pool"}, "umbp_pool"),
        # every leaf, not any
        (_multi(FABRIC, STORE), "mooncake_store"),
        (_multi(MORIIO, STORE), "mooncake_store, moriio"),
    ],
)
def test_the_pool_is_refused_over_a_transport_no_run_has_covered(
    check, transfer, others
):
    want = f"only under moriio_fabric, not under {others}$"
    with pytest.raises(ValueError, match=f"ATOM_M3_SPARSE_KV_NVFP4: .*{want}"):
        check(kv_transfer_config=transfer)


def test_the_rules_apply_to_the_pool_alone(check, monkeypatch):
    monkeypatch.delenv("ATOM_M3_SPARSE_KV_NVFP4")
    check(tensor_parallel_size=8, arch="gfx950", kv_cache_block_size=256)
    check(kv_transfer_config=_multi(MORIIO, STORE))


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
    cfg = SimpleNamespace(**SPARSE, **fields)
    assert reuses_index_topk(cfg) is reuses
    assert reuses is any(should_skip_index_topk(cfg, layer)[0] for layer in range(6))


BLOCK, HEAD_DIM = 128, 128


def _pool(heads, layers=2, layout=TOKEN_NVFP4):
    return MhaKvPool(
        layers=layers,
        block_size=BLOCK,
        num_kv_heads=heads,
        head_dim=HEAD_DIM,
        kv_dtype=torch.float8_e4m3fn,
        layout=layout,
    )


@pytest.mark.parametrize("heads", [1, 4])
def test_the_pool_is_a_payload_and_a_scale_plane_for_k_and_v(heads):
    layers = 60
    pool = _pool(heads, layers)
    # Per (token, head): 64 B of payload and 8 B of E4M3 scales, for K and V.
    assert pool.entry_bytes == layers * 2 * heads * BLOCK * 72
    assert _pool(heads, layers, layout=None).entry_bytes == (
        layers * 2 * heads * BLOCK * 132
    )
    pool.allocate(3, "cpu")
    k, v = pool.kv_views(5)
    k_scale, v_scale = pool.scale_views(5)
    assert k.shape == v.shape == (3, heads, BLOCK, 64) and k.dtype == torch.uint8
    assert k_scale.shape == v_scale.shape == (3, heads, BLOCK, 8)
    assert k_scale.dtype == torch.uint8
    # Fields and layers do not alias: a write to one layer's K leaves the rest alone.
    k.fill_(7)
    for other in (v, k_scale, v_scale, pool.kv_views(4)[0], pool.kv_views(6)[0]):
        assert not other.any()


def test_a_page_the_kernels_do_not_read_is_refused():
    with pytest.raises(ValueError, match="128 tokens of head_dim 128"):
        MhaKvPool(
            layers=1,
            block_size=64,
            num_kv_heads=1,
            head_dim=HEAD_DIM,
            kv_dtype=torch.float8_e4m3fn,
            layout=TOKEN_NVFP4,
        )


@pytest.mark.parametrize("layout", [None, Mxfp4KvLayout(), Nvfp4KvLayout()])
def test_the_other_layouts_bind_nothing(layout):
    pool = _pool(4, layout=layout)
    pool.layout.bind(object(), pool, None)  # an attribute set on `object()` raises
    assert pool.layout_state is None


def test_geometry_name():
    # KV-transfer region roles carry it; the default is what they had before.
    assert str(KvGeometry(1, 128)) == "h1d128"
    assert str(KvGeometry(1, 128, TOKEN_NVFP4)) == "h1d128nvfp4"


@pytest.mark.parametrize("heads", [1, 4])
def test_transfer_units_name_the_format_and_cut_by_head(heads):
    """A P/D unit is one run of this rank's heads, and names its format, so a peer whose
    cache is fp8 does not pair with it."""
    pool = _pool(heads)
    pool.allocate(3, "cpu")
    pages = pool.transfer_pages("mha", "mha.x", [10, 11], [16, 16])
    units = {
        (p.unit_spec.field, p.unit_spec.dim, p.unit_spec.dtype, p.head_major_runs)
        for p in pages
    }
    assert units == {
        ("k", 128, "nvfp4", (heads, (BLOCK * 64,))),
        ("v", 128, "nvfp4", (heads, (BLOCK * 64,))),
        ("k_scale", 8, "e4m3", (heads, (BLOCK * 8,))),
        ("v_scale", 8, "e4m3", (heads, (BLOCK * 8,))),
    }
    assert {p.unit_spec.layer for p in pages} == {10, 11}
